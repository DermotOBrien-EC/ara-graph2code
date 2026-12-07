"""A small, self-contained subprocess helper with a hard wall-clock timeout.

This is a deliberately independent copy of the "run under a timeout, kill the
whole process group" pattern (cf. the benchmark runner's ``_proc.run_timed``).
Step-2 must not import anything from ``experiments/`` or ``runner/`` (ADR 0004,
plan A11), so the logic is re-implemented here rather than shared.

The synthesized/canned module may spawn children of its own, so a plain
``subprocess.run(timeout=)`` — which kills only the direct child and orphans the
tree — is not enough. We start a new session (its own process group) and, on
timeout, signal the whole group: SIGTERM, a short grace, then SIGKILL.
``run_timed`` never raises for a timeout: it returns ``timed_out=True`` so the
caller can record a terminal state and still clean up.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess  # noqa: S404 - fixed argv lists, never a shell string
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProcResult:
    """Outcome of a single timed subprocess run."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float


def run_timed(
    cmd: Sequence[str],
    *,
    timeout_s: float,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    grace_s: float = 10.0,
    max_capture_bytes: int | None = None,
) -> ProcResult:
    """Run ``cmd`` (no shell) under a hard wall-clock timeout.

    On timeout the entire process group is killed (SIGTERM, grace, SIGKILL) and
    ``timed_out=True`` is returned. The call never raises for a timeout.

    ``max_capture_bytes`` bounds how much stdout/stderr is retained PER stream.
    For an UNTRUSTED child (a synthesized module in the sandbox), an uncapped
    ``communicate()`` would buffer the whole output in host memory — a module
    spewing gigabytes to stdout could OOM the trusted harness before the
    timeout fires. When set, reader threads keep only the last
    ``max_capture_bytes`` of each stream and drain the rest, so memory is
    bounded and the child never blocks on a full pipe. When None (a trusted
    child) the plain ``communicate()`` path is used.
    """
    start = time.monotonic()
    proc = subprocess.Popen(  # noqa: S603 - argv list built by the harness
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    if max_capture_bytes is None:
        timed_out, out, err = _communicate_unbounded(proc, timeout_s, grace_s)
    else:
        timed_out, out, err = _communicate_bounded(
            proc, timeout_s, grace_s, max_capture_bytes
        )
    return ProcResult(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=out,
        stderr=err,
        timed_out=timed_out,
        duration_s=time.monotonic() - start,
    )


def _communicate_unbounded(
    proc: subprocess.Popen[str], timeout_s: float, grace_s: float
) -> tuple[bool, str, str]:
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return False, out or "", err or ""
    except subprocess.TimeoutExpired:
        _kill_group(proc, grace_s)
        # Bound the recovery read: the group SIGKILL should close the inherited
        # pipes promptly, but a descendant that escaped the group could hold them
        # open and hang an unbounded communicate() — defeating this backstop.
        try:
            out, err = proc.communicate(timeout=grace_s)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        return True, out or "", err or ""


def _communicate_bounded(
    proc: subprocess.Popen[str], timeout_s: float, grace_s: float, cap: int
) -> tuple[bool, str, str]:
    out_tail = _Tail(cap)
    err_tail = _Tail(cap)
    threads = [
        threading.Thread(target=_drain, args=(proc.stdout, out_tail), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, err_tail), daemon=True),
    ]
    for t in threads:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
    # ALWAYS reap the whole process group, whether the child timed out OR exited
    # normally. `proc.wait()` returns when the DIRECT child exits — but if it
    # forked a descendant that inherited stdout/stderr, that descendant keeps the
    # pipes open (blocking the drain threads forever) and would be orphaned. The
    # unbounded ``communicate()`` path blocks on EOF until its own timeout for the
    # same reason; here we force closure by killing the group. Idempotent when the
    # group is already gone (``_kill_group`` swallows ProcessLookupError/EPERM).
    _kill_group(proc, grace_s)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=grace_s)
    # Killing the group closes the pipes, so the drain threads reach EOF and exit.
    for t in threads:
        t.join(timeout=grace_s)
    return timed_out, out_tail.text(), err_tail.text()


class _Tail:
    """Keeps only the last ``cap`` characters read from a stream."""

    def __init__(self, cap: int) -> None:
        self._cap = cap
        self._buf = ""

    def feed(self, chunk: str) -> None:
        self._buf = (self._buf + chunk)[-self._cap :]

    def text(self) -> str:
        return self._buf


def _drain(stream: object, tail: _Tail) -> None:
    if stream is None:  # pragma: no cover - pipes are always created above
        return
    with contextlib.suppress(ValueError, OSError):
        while True:
            chunk = stream.read(65536)  # type: ignore[attr-defined]
            if not chunk:
                break
            tail.feed(chunk)


def _kill_group(proc: subprocess.Popen[str], grace_s: float) -> None:
    # With start_new_session=True the direct child IS the group leader, so the
    # group id equals proc.pid. Use that directly: once the leader exits it can
    # become a zombie and os.getpgid() raises ProcessLookupError on macOS/BSD,
    # which would skip the group kill and let a SIGTERM-ignoring grandchild
    # survive. The group persists (by this number) while any member is alive.
    #
    # Suppress PermissionError as well as ProcessLookupError: once the group
    # drains, the pgid number can be reused by a foreign group and killpg then
    # raises EPERM. Either way nothing of ours is left to signal, so returning is
    # correct and preserves the "never raises" contract.
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
