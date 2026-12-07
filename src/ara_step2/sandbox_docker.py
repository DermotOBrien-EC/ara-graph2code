"""Step-2-owned Docker sandbox (plan A8): a thin wrapper over the ``docker``
CLI. No import from the benchmark tree (plan A11) — the isolation surface here
is deliberately small: build one digest-pinned image from the fixture's hashed
``requirements.lock`` (trusted, network-ON, outside the boundary), then run the
untrusted module with no network, read-only mounts, and dropped privileges.

Execution flags (A8): ``--network none --cap-drop ALL --security-opt
no-new-privileges --read-only --pids-limit 512 --user 65534:65534``.

Write isolation for an UNTRUSTED module — NO host directory is mounted
writable. The module's only writable surfaces are ``/work/out`` (a docker
NAMED VOLUME, whose storage lives inside the Docker VM's own disk, never the
host filesystem via a bind mount) and tmpfs ``/tmp``. So a many-files or
huge-file write can at worst fill the recoverable VM volume (removed after each
run), not the host disk. The staged inputs are bind-mounted READ-ONLY. The
harness retrieves the one result artifact with ``docker cp`` from the (still
present, non-``--rm``) container — a named volume survives ``docker cp`` after
the container exits, unlike a tmpfs. A one-shot root ``chown`` init makes the
fresh (root-owned) volume writable by the non-root module.

Memory/cpu/timeout defaults are sized so a full-table reproduction (the brief
does not pre-select cells, A5i) fits; they are caller-tunable.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .subproc import ProcResult, run_timed

CONTAINER_STAGED = "/work/staged"
CONTAINER_OUT = "/work/out"  # docker named volume the module writes to
RESULTS_NAME = "results.json"
MODULE_NAME = "module.py"
SANDBOX_UID = "65534"  # nobody
# How much container stdout/stderr the harness retains (repair needs only a
# tail; the cap stops a spew from OOM-ing the host on capture).
CAPTURE_CAP_BYTES = 256 * 1024

_PKG_DIR = Path(__file__).resolve().parent
DEFAULT_DOCKERFILE = _PKG_DIR / "Dockerfile"


@dataclass(frozen=True)
class SandboxRun:
    """Outcome of one sandboxed module execution."""

    proc: ProcResult
    results_path: Path  # host path where results.json lands (may not exist)
    # Harness-authored classification, set ONLY when sandbox setup failed
    # before the module ran. Downstream classification must key on this field,
    # never on proc.stderr: once the module has run, stderr is UNTRUSTED
    # module-authored bytes, and a spoofed marker there would both mislabel a
    # module failure as an env flake and flow into the errors-only repair
    # channel (plan A5i forbids module bytes on that channel).
    setup_error: str | None = None


def docker_available(timeout_s: float = 15.0) -> bool:
    """True when a docker CLI + reachable daemon exist."""
    if shutil.which("docker") is None:
        return False
    return run_timed(["docker", "info"], timeout_s=timeout_s).returncode == 0


def docker_image_available(image: str, timeout_s: float = 30.0) -> bool:
    """True when ``image`` already exists locally."""
    if shutil.which("docker") is None:
        return False
    res = run_timed(["docker", "image", "inspect", image], timeout_s=timeout_s)
    return res.returncode == 0 and not res.timed_out


def build_image(
    requirements_lock: Path,
    *,
    tag: str,
    dockerfile: Path = DEFAULT_DOCKERFILE,
    timeout_s: float = 1800.0,
) -> ProcResult:
    """Build the pinned execution image (trusted step, network ON).

    The Dockerfile pins the base by digest and installs the fixture's hashed
    lock with ``pip --require-hashes`` — the runtime env is reproducible and
    tamper-evident. Returns the build's ProcResult (caller checks returncode).
    """
    if not requirements_lock.is_file():
        return ProcResult(
            returncode=2,
            stdout="",
            stderr=f"requirements lock not found: {requirements_lock}",
            timed_out=False,
            duration_s=0.0,
        )
    with tempfile.TemporaryDirectory(prefix="ara-step2-img-") as ctx:
        ctx_path = Path(ctx)
        shutil.copy2(dockerfile, ctx_path / "Dockerfile")
        shutil.copy2(requirements_lock, ctx_path / "requirements.lock")
        return run_timed(
            ["docker", "build", "-t", tag, str(ctx_path)],
            timeout_s=timeout_s,
        )


# Ceiling on the module's output file, enforced both in-container (an fsize
# ulimit, in 512-byte blocks) and host-side before read (execute._collect). A
# well-formed 64-cell table is < 10 KB; 16 MB is generous headroom while
# preventing a multi-GB results.json from OOM-ing the host on read.
MAX_RESULTS_BYTES = 16 * 1024 * 1024
_FSIZE_BLOCKS = MAX_RESULTS_BYTES // 512


def _setup_failure(step: str, res: ProcResult, results_path: Path) -> SandboxRun:
    reason = "timed out" if res.timed_out else f"exit {res.returncode}"
    classification = f"sandbox_setup:{step}: docker {step} {reason}"
    detail = res.stderr[-2000:] if res.stderr else res.stdout[-2000:]
    stderr = f"{classification}\n{detail}" if detail else classification
    proc = ProcResult(
        returncode=res.returncode if res.returncode != 0 else 1,
        stdout=res.stdout,
        stderr=stderr,
        timed_out=res.timed_out,
        duration_s=res.duration_s,
    )
    return SandboxRun(proc=proc, results_path=results_path, setup_error=classification)


def _run_names(exec_dir: Path) -> tuple[str, str]:
    """A (container, volume) name pair, globally unique per run. The exec-dir
    basename alone (``exec_repair`` etc.) collides ACROSS concurrent ``synth``
    runs — and a timeout in one would then reap the other's container/volume —
    so mix in a short hash of the FULL resolved path. Deterministic (no
    Date/random, which the workflow env forbids)."""
    full = str(exec_dir.resolve())
    digest = hashlib.sha256(full.encode()).hexdigest()[:12]
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", exec_dir.resolve().name)
    stem = f"ara-step2-{base}-{digest}"
    return stem, f"{stem}-out"


def _sandbox_common_flags(*, memory: str, cpus: str) -> list[str]:
    """Hardening/resource flags shared by the real run and preflight probe.

    Keep mount and command-specific flags out of this helper so the probe can
    prove the same Docker resource/security shape without staging any inputs.
    """
    return [
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--pids-limit",
        "512",
        "--memory",
        memory,
        "--cpus",
        cpus,
        "--ulimit",
        f"fsize={_FSIZE_BLOCKS}",
        "--user",
        f"{SANDBOX_UID}:{SANDBOX_UID}",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",  # noqa: S108 - container mount, not host tmp
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
    ]


def sandbox_probe(
    image: str,
    *,
    memory: str = "8g",
    cpus: str = "4",
    timeout_s: float = 120.0,
) -> ProcResult:
    """Prove Docker can start a container with the sandbox's flag shape.

    This runs before staging/model traffic so host/daemon misconfiguration
    (for example a Colima VM smaller than ``--cpus``) is classified as an
    environment preflight failure, not as a module error.
    """
    cmd = [
        "docker",
        "run",
        "--rm",
        *_sandbox_common_flags(memory=memory, cpus=cpus),
        image,
        "python",
        "-c",
        "pass",
    ]
    return run_timed(cmd, timeout_s=timeout_s, max_capture_bytes=CAPTURE_CAP_BYTES)


def run_module_sandboxed(
    image: str,
    exec_dir: Path,
    out_dir: Path,
    *,
    timeout_s: float = 1800.0,
    memory: str = "8g",
    cpus: str = "4",
    seed: int | None = None,
) -> SandboxRun:
    """Run ``python module.py --out /work/out/results.json`` inside the sandbox.

    ``exec_dir`` must contain ``module.py`` and its ``data/`` (real files — a
    symlink to the host would dangle inside the mount). It is mounted READ-ONLY.
    The module's ``--out`` is a docker NAMED VOLUME (VM-internal, not a host
    mount): a hostile module can at worst fill the recoverable volume, never the
    host disk. The container is NOT ``--rm`` (so a timeout kill and the
    ``docker cp`` retrieval can find it by name); container and volume are reaped
    here.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / RESULTS_NAME
    # Fresh output surface: a stale results.json from a prior repair round must
    # never be mistaken for this run's success (its absence == "wrote nothing").
    if results_path.exists() or results_path.is_symlink():
        results_path.unlink()
    name, volume = _run_names(exec_dir)
    try:
        create = run_timed(["docker", "volume", "create", volume], timeout_s=30.0)
        if create.returncode != 0 or create.timed_out:
            return _setup_failure("volume_create", create, results_path)
        # A fresh volume is root-owned; the module runs as nobody. Chown it via a
        # one-shot root, no-network container using the same pinned image.
        chown = run_timed(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--user",
                "0",
                "--mount",
                f"type=volume,src={volume},dst={CONTAINER_OUT}",
                image,
                "chown",
                f"{SANDBOX_UID}:{SANDBOX_UID}",
                CONTAINER_OUT,
            ],
            timeout_s=120.0,
        )
        if chown.returncode != 0 or chown.timed_out:
            return _setup_failure("volume_chown", chown, results_path)
        cmd = sandbox_run_command(
            image, exec_dir, volume, memory=memory, cpus=cpus, name=name, seed=seed
        )
        proc = run_timed(cmd, timeout_s=timeout_s, max_capture_bytes=CAPTURE_CAP_BYTES)
        # Retrieve the one artifact from the VM-internal volume to the host. Only
        # this trusted cp writes ``out_dir``; the module never sees a host mount.
        # Best-effort: if the module wrote nothing, cp fails and results_path
        # simply stays absent (-> _collect reports no_output).
        run_timed(
            [
                "docker",
                "cp",
                f"{name}:{CONTAINER_OUT}/{RESULTS_NAME}",
                str(results_path),
            ],
            timeout_s=120.0,
        )
    finally:
        # Always reap the (non --rm) container AND the volume. On timeout the
        # rm -f also stops a SIGTERM-ignoring module the CLI-process-group kill
        # could not reach (docker does not proxy SIGKILL).
        run_timed(["docker", "rm", "-f", name], timeout_s=30.0)
        run_timed(["docker", "volume", "rm", volume], timeout_s=30.0)
    return SandboxRun(proc=proc, results_path=results_path)


def sandbox_run_command(
    image: str,
    exec_dir: Path,
    volume: str,
    *,
    memory: str = "8g",
    cpus: str = "4",
    name: str | None = None,
    seed: int | None = None,
) -> list[str]:
    """The exact argv ``run_module_sandboxed`` would execute (unit-testable
    without a daemon; keeps the A8 flag set assertable in CI).

    The module writes its ``--out`` directly to the named ``volume`` mounted at
    ``/work/out`` (VM-internal, not a host bind mount); the harness retrieves it
    afterward with ``docker cp``. No host directory is mounted writable.
    """
    cmd = ["docker", "run"]
    if name is not None:
        cmd += ["--name", name]
    cmd += [
        *_sandbox_common_flags(memory=memory, cpus=cpus),
        "-v",
        f"{exec_dir.resolve()}:{CONTAINER_STAGED}:ro",
        "--mount",
        f"type=volume,src={volume},dst={CONTAINER_OUT}",
        "-w",
        CONTAINER_STAGED,
        image,
        "python",
        f"{CONTAINER_STAGED}/{MODULE_NAME}",
        "--out",
        f"{CONTAINER_OUT}/{RESULTS_NAME}",
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    return cmd
