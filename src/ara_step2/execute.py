"""Drive the executed module: stage module + data, run it, collect records.

M0 executes the trusted canned module on a plain venv subprocess (no Docker;
that is the M1 gate, plan A8). The invocation contract is solely
``python module.py --out <path>`` (plan A9): the module reads its data from a
``data/`` directory next to itself and writes exactly ``<out_path>`` — a
harness-provided writable location, never the (later read-only) staged dir.

Nothing here imports numpy/pandas/sklearn; the heavy science runs only inside
the child process, so the core harness tests stay dependency-free.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .subproc import ProcResult, run_timed

STAGED_MODULE_NAME = "module.py"
STAGED_DATA_DIRNAME = "data"
PERTURB_SCHEME = "rel-std-v2"
# Empirical gate calibration for rel-std-v2: 1% relative jitter followed the
# requested formula but still left the real ETT OLS/DLinear canned acceptances
# below assess.py's fixed 1e-3 movement floor after each module recomputed its
# own train-split z-score. 5% is the smallest tested round value with clear
# margin on those fixtures, while preserving the same scale-aware, positive,
# deterministic perturbation shape.
DEFAULT_REL_EPS = 0.05


@dataclass(frozen=True)
class ExecuteResult:
    """Outcome of executing a module and reading back its records."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    out_path: Path
    wrote_output: bool
    records: list[dict[str, Any]] | None
    error: str | None

    @property
    def ok(self) -> bool:
        return self.error is None and self.records is not None


def stage_module(module_path: Path, data_dir: Path, staged_root: Path) -> Path:
    """Assemble a staged run dir: copy the module, link the data beside it.

    Returns the staged module path. The module is copied (a real file, so its
    ``__file__`` resolves to ``staged_root``); the data dir is symlinked so the
    module's ``data/`` sits next to it without duplicating large CSVs.
    """
    staged_root.mkdir(parents=True, exist_ok=True)
    staged_module = staged_root / STAGED_MODULE_NAME
    shutil.copy2(module_path, staged_module)

    staged_data = staged_root / STAGED_DATA_DIRNAME
    if staged_data.exists() or staged_data.is_symlink():
        if staged_data.is_symlink() or staged_data.is_file():
            staged_data.unlink()
        else:
            shutil.rmtree(staged_data)
    staged_data.symlink_to(data_dir.resolve(), target_is_directory=True)
    return staged_module


def run_module(
    module_path: Path,
    out_path: Path,
    *,
    timeout_s: float = 600.0,
    env: Mapping[str, str] | None = None,
    python: str = sys.executable,
    seed: int | None = None,
) -> ExecuteResult:
    """Run ``python module.py --out <out_path> [--seed N]`` and read back the
    records. ``seed`` is passed only for stochastic fixtures (M3 ``--runs N``:
    the module contract requires deriving ALL stochastic init from it).

    The module owns writing ``out_path``; this reads it only after a clean exit.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Resolve BEFORE spawning: the subprocess runs with cwd=module dir, so a
    # caller-relative module/out path would be re-resolved against that cwd
    # (module path doubled -> interpreter exit 2; latent until a relative
    # --work was used).
    module_path = module_path.resolve()
    out_path = out_path.resolve()
    cmd = [python, str(module_path), "--out", str(out_path)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    proc: ProcResult = run_timed(
        cmd,
        timeout_s=timeout_s,
        cwd=module_path.parent,
        env=env,
    )
    return _collect(proc, out_path)


def execute_canned(
    module_path: Path,
    data_dir: Path,
    out_path: Path,
    staged_root: Path,
    *,
    timeout_s: float = 600.0,
    python: str = sys.executable,
    seed: int | None = None,
) -> ExecuteResult:
    """Stage then run a module against ``data_dir``, writing to ``out_path``."""
    staged_module = stage_module(module_path, data_dir, staged_root)
    return run_module(
        staged_module, out_path, timeout_s=timeout_s, python=python, seed=seed
    )


def stage_execution_dir(module_path: Path, data_dir: Path, exec_root: Path) -> Path:
    """Assemble a container-mountable execution dir: module.py + a COPY of the
    data (unlike :func:`stage_module`'s symlink — a symlink to a host path
    dangles inside the container's read-only bind mount). Re-stages from
    scratch each call so a repair run never sees stale state."""
    if exec_root.exists():
        shutil.rmtree(exec_root)
    exec_root.mkdir(parents=True)
    shutil.copy2(module_path, exec_root / STAGED_MODULE_NAME)
    shutil.copytree(data_dir, exec_root / STAGED_DATA_DIRNAME, symlinks=False)
    return exec_root


def execute_sandboxed(
    module_path: Path,
    data_dir: Path,
    exec_root: Path,
    out_dir: Path,
    *,
    image: str,
    timeout_s: float = 1800.0,
    memory: str = "8g",
    cpus: str = "4",
    seed: int | None = None,
) -> ExecuteResult:
    """Run an UNTRUSTED (live-synthesized) module in the Docker sandbox (plan
    A8 — the hard M1 gate) and read back its records. Same collection contract
    as the venv path."""
    from .sandbox_docker import run_module_sandboxed

    exec_dir = stage_execution_dir(module_path, data_dir, exec_root)
    run = run_module_sandboxed(
        image,
        exec_dir,
        out_dir,
        timeout_s=timeout_s,
        memory=memory,
        cpus=cpus,
        seed=seed,
    )
    return _collect(run.proc, run.results_path, setup_error=run.setup_error)


# Host-side ceiling on the output file before it is read into memory. An
# untrusted module writes to a host-disk bind mount (not the size-capped tmpfs),
# so a multi-GB results.json would OOM the trusted host at read_text/json.loads.
# A well-formed 64-cell table is < 10 KB. Mirrors sandbox_docker.MAX_RESULTS_BYTES.
MAX_RESULTS_BYTES = 16 * 1024 * 1024


def _collect(
    proc: ProcResult, out_path: Path, *, setup_error: str | None = None
) -> ExecuteResult:
    wrote_output = out_path.is_file()
    records: list[dict[str, Any]] | None = None
    error: str | None = None

    # ``setup_error`` is the ONLY sandbox-setup signal: it is harness-authored
    # (SandboxRun.setup_error). Never classify from proc.stderr — after the
    # module runs, stderr is module-authored and a spoofed "sandbox_setup:"
    # marker would mislabel a module failure AND leak module bytes into the
    # errors-only repair channel via _error_feedback.
    if setup_error is not None:
        error = setup_error
    elif proc.timed_out:
        error = "timed_out"
    elif proc.returncode != 0:
        error = f"nonzero_exit:{proc.returncode}"
    elif not wrote_output:
        error = "no_output"
    elif out_path.stat().st_size > MAX_RESULTS_BYTES:
        # Guard BEFORE read_text/json.loads materialize the file in memory.
        error = f"output_too_large:{out_path.stat().st_size}"
    else:
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            error = f"invalid_json:{exc.msg}"
        else:
            if not isinstance(loaded, list):
                error = "output_not_a_list"
            else:
                records = loaded

    return ExecuteResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        timed_out=proc.timed_out,
        duration_s=proc.duration_s,
        out_path=out_path,
        wrote_output=wrote_output,
        records=records,
        error=error,
    )


def perturb_data_dir(
    src_dir: Path, dst_dir: Path, *, rel_eps: float = DEFAULT_REL_EPS
) -> Path:
    """Copy ``src_dir`` to ``dst_dir`` under perturbation scheme
    ``PERTURB_SCHEME == "rel-std-v2"``: add a small scale-aware NON-UNIFORM
    jitter to every parseable numeric cell of every delimited matrix (``.csv``
    comma OR semicolon, and ``.tsv``; delimiter sniffed and preserved).
    Non-numeric columns like a date are left as-is.
    Non-finite sentinels (``NaN``, infinities, overflow spellings) are copied
    byte-verbatim so both execution legs see the same missing/invalid marker.

    The jitter must be BOTH non-uniform and non-cancelling. Non-uniform because a
    uniform shift or scale cancels under per-channel z-scoring (it would leave a
    real reproduction's metric unchanged and falsely trip the anti-hardcode check,
    plan A5iii). Non-cancelling (strictly positive) because a zero-sum jitter
    leaves a sum/mean-style statistic unchanged for the same reason.

    This v2 scheme defaults to 5% and is relative to each numeric column's
    dispersion:
    ``rel_eps * column_scale * (1..7)``. That makes post-z-scoring movement on
    the order of ``rel_eps * (1..7)`` channel standard deviations regardless of
    raw units. The previous absolute jitter produced the live false positive this
    guards against: a precise FreqLite reproduction on ETT-scale columns moved
    only below assess.py's 1e-3 movement floor, so it was flagged as hardcoded.

    This is a NEW EXPERIMENTAL CONDITION for the perturbation check. Runs before
    and after ``rel-std-v2`` are different conditions in the ADR-0005 sense, and
    evidence READMEs must name which jitter scheme was in force. Dependency-free
    (stdlib csv), so the harness needs no pandas.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.iterdir()):
        dst = dst_dir / src.name
        if src.is_dir():
            perturb_data_dir(src, dst, rel_eps=rel_eps)
        elif src.suffix.lower() in _MATRIX_SUFFIXES:
            _perturb_matrix(src, dst, rel_eps)
        elif src.is_file():
            shutil.copy2(src, dst)
    return dst_dir


def perturbation_changed_data(real_dir: Path, perturbed_dir: Path) -> bool:
    """True if the perturbation actually moved at least one NUMERIC data cell.

    False means the perturbation was a NO-OP — a non-CSV/non-numeric dataset
    copied verbatim (Codex [high], round 16), or a matrix with no numeric
    cells — so the anti-hardcode MOVEMENT check cannot run: the caller marks
    the guard inconclusive rather than falsely hardcode-suspect.

    Compared SEMANTICALLY on parsed numeric cells, NOT bytes (Codex round-16
    review): ``csv.writer`` can re-quote or re-line-end an all-categorical CSV
    so the bytes differ while no number moved — a byte check would wrongly
    call that effective and flag a genuine categorical computation hardcoded.
    A non-matrix file is copied verbatim (no numeric perturbation), so it never
    signals movement; a structural change (a file missing on one side) does."""
    for rp in sorted(real_dir.rglob("*")):
        if not rp.is_file():
            continue
        pp = perturbed_dir / rp.relative_to(real_dir)
        if not pp.is_file():
            return True  # structural change: the tree moved
        if rp.suffix.lower() not in _MATRIX_SUFFIXES:
            continue  # copied verbatim — no numeric cell was perturbed
        if _numeric_cells_differ(rp, pp):
            return True
    return False


def _matrix_rows(path: Path) -> list[list[str]]:
    """Parse a matrix file to rows-of-cells the same way ``_perturb_matrix``
    reads it (sniffed dialect, else wide-matrix delimiter, else single column)."""
    with path.open(newline="", encoding="utf-8") as fh:
        text = fh.read()
    rows, _ = _matrix_dialect_and_rows(text)
    return rows


def _numeric_cells_differ(real_path: Path, pert_path: Path) -> bool:
    """True if any aligned cell that is numeric in the real matrix has a
    different parsed value in the perturbed one — i.e. a real number moved."""
    r_rows, p_rows = _matrix_rows(real_path), _matrix_rows(pert_path)
    for r in range(min(len(r_rows), len(p_rows))):
        for c in range(min(len(r_rows[r]), len(p_rows[r]))):
            rnum, _ = _parse_cell_number(r_rows[r][c])
            if rnum is None or not math.isfinite(rnum):
                continue
            pnum, _ = _parse_cell_number(p_rows[r][c])
            if pnum is None or rnum != pnum:
                return True
    return False


# Delimited numeric matrices we perturb. A '.tsv' is tab-delimited and a '.csv'
# may be comma OR semicolon (Codex [high], improvements round 13: handling only
# comma-.csv left semicolon/TSV data UNPERTURBED, so a genuine data-dependent
# module's real and perturbed legs were identical and it was falsely flagged
# hardcode-suspect). The delimiter is sniffed per file and preserved on write.
_MATRIX_SUFFIXES = frozenset({".csv", ".tsv"})
_MATRIX_DELIMITERS = ",;\t|"

# A wide numeric matrix (e.g. a flattened-pixel classification CSV, 785+ columns)
# defeats csv.Sniffer: its 8 KiB sample can be a single header row, so it raises
# "Could not determine delimiter" and the old single-column fallback treated the
# ENTIRE matrix as one non-numeric column -> perturbation no-op -> the anti-
# hardcode guard went INCONCLUSIVE, defeating the reason to stage pixels as CSV
# (S-GAI tabular fixture). On sniff-failure we therefore detect a delimiter that
# splits the sampled lines into a CONSISTENT field count >= this many. The >= 3
# floor is what keeps the round-15 lone decimal-comma value ('1,23' -> 2 fields)
# in the single-column fallback: a 2-field split is never wide enough to choose.
_WIDE_MATRIX_MIN_FIELDS = 3
_WIDE_MATRIX_SAMPLE_LINES = 12


def _dialect_for(delimiter: str) -> type[csv.Dialect]:
    """A minimal csv.Dialect for an explicitly detected ``delimiter``. Mirrors
    the csv.Sniffer default line terminator ('\\r\\n') so a fixed-delimiter
    write-back matches the sniffed path byte-for-byte in shape."""

    class _Detected(csv.Dialect):
        delimiter = ""  # set below (class body cannot see the argument)
        quotechar = '"'
        doublequote = True
        skipinitialspace = False
        lineterminator = "\r\n"
        quoting = csv.QUOTE_MINIMAL

    _Detected.delimiter = delimiter
    return _Detected


def _detect_wide_delimiter(text: str) -> str | None:
    """Return a delimiter that splits the first sampled non-empty lines into an
    identical field count >= ``_WIDE_MATRIX_MIN_FIELDS``, else None. Only used
    when csv.Sniffer fails; deterministic (first candidate in delimiter order).

    Intentional asymmetry with the redaction scanner (staging._scan_matrix): the
    scanner is CONTAMINATION-critical and scans under EVERY qualifying delimiter
    so an ambiguous field separator cannot hide an in-cell decimal-comma leak.
    The PERTURBATION only needs to change numeric data; if this deterministic
    pick is the wrong one on an ambiguous matrix, the write-back jitters the
    wrong cells and ``perturbation_changed_data`` simply reports no change ->
    the anti-hardcode guard goes INCONCLUSIVE (fail-safe: it never awards
    reproduction credit), so a wrong pick cannot leak or falsely pass."""
    lines = [ln for ln in text.splitlines() if ln][:_WIDE_MATRIX_SAMPLE_LINES]
    if len(lines) < 2:
        return None
    for delim in _MATRIX_DELIMITERS:
        counts = {len(next(csv.reader([ln], delimiter=delim))) for ln in lines}
        if len(counts) == 1 and next(iter(counts)) >= _WIDE_MATRIX_MIN_FIELDS:
            return delim
    return None


def _matrix_dialect_and_rows(
    text: str,
) -> tuple[list[list[str]], type[csv.Dialect] | None]:
    """Parse a delimited matrix to ``(rows, dialect)``. csv.Sniffer is tried
    first; on failure a wide-matrix delimiter is detected (see
    ``_detect_wide_delimiter``); if none qualifies, each physical LINE is one
    cell (``dialect is None``) — the single-column fallback that preserves a
    lone decimal-comma value from being split (round 15)."""
    try:
        sniffed = csv.Sniffer().sniff(text[:8192], delimiters=_MATRIX_DELIMITERS)
        return list(csv.reader(io.StringIO(text), sniffed)), sniffed
    except csv.Error:
        pass
    delim = _detect_wide_delimiter(text)
    if delim is not None:
        dialect = _dialect_for(delim)
        return list(csv.reader(io.StringIO(text), dialect)), dialect
    return [[line] for line in text.splitlines()], None


def _perturb_matrix(src: Path, dst: Path, rel_eps: float) -> None:
    """Perturb one delimited numeric matrix, preserving its dialect."""
    with src.open(newline="", encoding="utf-8") as fh:
        text = fh.read()
    rows, dialect = _matrix_dialect_and_rows(text)
    values_by_col: dict[int, list[float]] = {}
    for r in range(1, len(rows)):  # row 0 is the header
        for c in range(len(rows[r])):
            num, _ = _parse_cell_number(rows[r][c])
            if num is not None and math.isfinite(num):
                values_by_col.setdefault(c, []).append(num)
    scales: dict[int, float] = {}
    for c, vals in values_by_col.items():
        mean = sum(vals) / len(vals)
        variance = sum((x - mean) ** 2 for x in vals) / len(vals)
        scale = math.sqrt(variance)
        if scale == 0.0:
            scale = max(abs(mean), 1.0)
        scales[c] = scale
    for r in range(1, len(rows)):  # row 0 is the header
        for c in range(len(rows[r])):
            num, decimal_comma = _parse_cell_number(rows[r][c])
            if num is None or not math.isfinite(num) or c not in scales:
                # Non-numeric, non-finite sentinel, or sentinel-only column:
                # keep it byte-identical across both execution legs.
                continue
            jitter = rel_eps * scales[c] * (1 + ((r * 131 + c * 17) % 7))
            out = repr(num + jitter)
            # Preserve a European decimal-comma cell's separator on write-back
            # (Codex [high], round 14: a '1,23' cell parsed but float() then
            # skipped it, leaving locale data unperturbed -> false hardcode).
            rows[r][c] = out.replace(".", ",") if decimal_comma else out
    with dst.open("w", newline="", encoding="utf-8") as fh:
        if dialect is None:
            # Single-column: write each cell on its own line (no delimiter),
            # preserving the file's trailing-newline shape.
            fh.write("\n".join(row[0] if row else "" for row in rows))
            if text.endswith("\n"):
                fh.write("\n")
        else:
            csv.writer(fh, dialect).writerows(rows)


_DECIMAL_COMMA_RE = re.compile(r"\A[+-]?[0-9]+,[0-9]+\Z")


def _parse_cell_number(cell: str) -> tuple[float | None, bool]:
    """Parse a matrix cell to ``(value, was_decimal_comma)``. Tries a plain
    ``float`` first; then a European decimal-comma value (``1,23`` -> 1.23) so
    locale-formatted data is perturbed too, not skipped as non-numeric."""
    try:
        return float(cell), False
    except ValueError:
        pass
    if _DECIMAL_COMMA_RE.match(cell.strip()):
        try:
            return float(cell.strip().replace(",", ".")), True
        except ValueError:
            return None, False
    return None, False
