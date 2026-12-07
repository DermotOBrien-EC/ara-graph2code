"""K-replicate runner and report aggregation for live Step-2 synthesis.

Failure-class precedence is intentionally fail-closed:

infra > client_error > no_module > module_crash > wrong_cells >
partial_coverage > value_miss > reproduced.

That ordering means environmental failures and synthesis/client failures keep
their root cause even if an assessment also carries lower-priority evidence.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SUMMARY_SCHEMA = "ara-step2/replicates-summary@4"
ASSESSMENT_NAME = "assessment.json"
SYNTH_META_NAME = "synth_meta.json"
REPLICATE_META_NAME = "replicate_meta.json"

# Relative-tolerance bands reported ALONGSIDE the frozen per-cell oracle band,
# so a draw's closeness is a curve (near-exact -> ballpark), not one pass/fail.
# The frozen band ("reproduced" per ADR-0006) stays the primary bar; these are
# recomputed from saved agent/oracle values and never touch the oracle. A draw
# is "reproduced within X%" when ALL scored cells satisfy
# |agent - oracle| <= X * |oracle|. (Analysis only -- see the technical report.)
REPORT_BANDS = (0.03, 0.05, 0.10, 0.15)

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _run_subprocess(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, check=False)  # noqa: S603


def _reasons(assessment: Mapping[str, Any] | None) -> list[str]:
    if assessment is None:
        return []
    raw = assessment.get("reasons")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, str)]


def _synth_status(synth_meta: Mapping[str, Any]) -> str | None:
    value = synth_meta.get("synth_status")
    return value if isinstance(value, str) else None


def _cells(assessment: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if assessment is None:
        return []
    raw = assessment.get("cells")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, Mapping)]


def _cell_key(cell: Mapping[str, Any]) -> tuple[str, int, str, str] | None:
    raw_key = cell.get("key")
    if isinstance(raw_key, (list, tuple)) and len(raw_key) == 4:
        dataset, horizon, metric, scale = raw_key
    else:
        dataset = cell.get("dataset")
        horizon = cell.get("horizon")
        metric = cell.get("metric")
        scale = cell.get("scale")
    if not (
        isinstance(dataset, str)
        and isinstance(horizon, int)
        and not isinstance(horizon, bool)
        and isinstance(metric, str)
        and isinstance(scale, str)
    ):
        return None
    return (dataset, horizon, metric, scale)


def _stray_keys_from_reasons(
    assessment: Mapping[str, Any] | None,
) -> list[tuple[str, int, str, str]]:
    out: list[tuple[str, int, str, str]] = []
    for reason in _reasons(assessment):
        prefix = "stray records not in oracle:"
        if not reason.startswith(prefix):
            continue
        try:
            parsed = ast.literal_eval(reason.removeprefix(prefix).strip())
        except (SyntaxError, ValueError):
            continue
        if not isinstance(parsed, list):
            continue
        for item in parsed:
            if (
                isinstance(item, tuple)
                and len(item) == 4
                and isinstance(item[0], str)
                and isinstance(item[1], int)
                and not isinstance(item[1], bool)
                and isinstance(item[2], str)
                and isinstance(item[3], str)
            ):
                out.append(item)
    return out


def scale_mismatch(assessment: Mapping[str, Any] | None) -> bool:
    """True when every unmatched oracle cell has a stray twin that differs
    only in scale — the draw computed the scored cells but on the wrong
    scale. Quantifies over the ORACLE's unmatched cells, not over strays: the
    agent may legitimately emit records for paper cells outside the oracle's
    scored slice (TASK.md asks it to cover what the paper reports), and those
    extra strays must not mask a pure scale miss.

    The source is the assessment's validated stray-record reason plus its cell
    keys. That keeps report-only deterministic and avoids reparsing raw sandbox
    output whose validation status is already summarized by assessment.json.
    """

    stray_keys = _stray_keys_from_reasons(assessment)
    if not stray_keys:
        return False
    unmatched = [
        key
        for cell in _cells(assessment)
        if cell.get("agent_value") is None and (key := _cell_key(cell))
    ]
    if not unmatched:
        return False
    for dataset, horizon, metric, scale in unmatched:
        if not any(
            (dataset, horizon, metric) == skey[:3] and scale != skey[3]
            for skey in stray_keys
        ):
            return False
    return True


def protocol_multiple(assessment: Mapping[str, Any] | None) -> bool:
    """True when missed value cells are consistently off by the horizon factor."""

    directions: set[str] = set()
    tolerance = math.log(1.10)
    for cell in _cells(assessment):
        if cell.get("within_paper") is True:
            continue

        raw_agent = cell.get("agent_value")
        raw_oracle = cell.get("oracle_value")
        if raw_agent is None or raw_oracle is None:
            continue

        agent_value = _numeric(raw_agent)
        oracle_value = _numeric(raw_oracle)
        key = _cell_key(cell)
        if agent_value is None or oracle_value is None or key is None:
            return False
        if (
            agent_value <= 0
            or oracle_value <= 0
            or not math.isfinite(agent_value)
            or not math.isfinite(oracle_value)
        ):
            return False

        horizon = key[1]
        if horizon <= 0:
            return False

        ratio_log = math.log(agent_value / oracle_value)
        horizon_log = math.log(horizon)
        is_times = abs(ratio_log - horizon_log) <= tolerance
        is_divided = abs(ratio_log + horizon_log) <= tolerance
        if is_times == is_divided:
            return False
        directions.add("times" if is_times else "divided")
        if len(directions) > 1:
            return False

    return bool(directions)


def classify_draw(assessment: dict[str, Any] | None, synth_meta: dict[str, Any]) -> str:
    """Classify one draw into the first matching failure class by precedence."""

    reasons = _reasons(assessment)
    reason_text = "\n".join(reasons)
    status = _synth_status(synth_meta)

    if any("sandbox_setup:" in reason for reason in reasons):
        return "infra"
    if status == "client_error":
        return "client_error"
    if status == "no_module" or synth_meta.get("module_file_exists") is False:
        return "no_module"

    cells = _cells(assessment)
    agent_values = [cell.get("agent_value") for cell in cells]
    any_agent_value = any(value is not None for value in agent_values)
    any_within_paper = any(cell.get("within_paper") is True for cell in cells)
    all_agent_missing = bool(cells) and all(value is None for value in agent_values)
    has_strays = bool(_stray_keys_from_reasons(assessment)) or bool(
        assessment and assessment.get("extra_records")
    )
    has_missing = "missing cells:" in reason_text
    crash_reason = any(
        token in reason_text
        for token in ("nonzero_exit", "timed_out", "timed out", " run 0 error:")
    )

    if crash_reason and not any_agent_value and not has_strays:
        return "module_crash"
    if has_strays and has_missing and all_agent_missing:
        return "wrong_cells"
    if assessment and assessment.get("outcome") != "reproducible" and any_within_paper:
        return "partial_coverage"
    if assessment and assessment.get("outcome") != "reproducible" and any_agent_value:
        return "value_miss"
    if assessment and assessment.get("outcome") == "reproducible":
        return "reproduced"
    return "module_crash" if synth_meta.get("eval_status") == "error" else "no_module"


def _load_json_object(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _load_synth_meta(
    draw_dir: Path, assessment: Mapping[str, Any] | None
) -> dict[str, Any]:
    raw = _load_json_object(draw_dir / SYNTH_META_NAME)
    meta: dict[str, Any] = raw if raw is not None else {}
    if not meta and assessment is not None:
        synth = assessment.get("synth")
        if isinstance(synth, dict):
            meta = dict(synth)
    if meta or assessment is not None:
        meta["module_file_exists"] = (draw_dir / "module.py").is_file()
    return meta


def _draw_dirs(work_root: Path, explicit_dirs: Sequence[str] | None) -> list[Path]:
    if explicit_dirs:
        return [Path(item) for item in explicit_dirs]
    return sorted(path for path in work_root.glob("r*") if path.is_dir())


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int_meta(meta: Mapping[str, Any], key: str) -> int:
    value = meta.get(key)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _float_meta(meta: Mapping[str, Any], key: str) -> float | None:
    value = meta.get(key)
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _str_meta(meta: Mapping[str, Any], key: str) -> str | None:
    value = meta.get(key)
    return value if isinstance(value, str) else None


def _draw_row(draw_dir: Path) -> dict[str, Any]:
    assessment = _load_json_object(draw_dir / ASSESSMENT_NAME)
    synth_meta = _load_synth_meta(draw_dir, assessment)
    replicate_meta = _load_json_object(draw_dir / REPLICATE_META_NAME) or {}
    if assessment is None and not synth_meta:
        failure_class = "unknown"
    else:
        failure_class = classify_draw(assessment, synth_meta)
    cells = _cells(assessment)
    matched_cells = sum(1 for cell in cells if cell.get("within_paper") is True)
    exit_returncode = replicate_meta.get("exit_returncode")
    exit_hint = (
        f"subprocess_exit:{exit_returncode}"
        if isinstance(exit_returncode, int) and exit_returncode != 0
        else None
    )
    return {
        "dir": str(draw_dir),
        "outcome": assessment.get("outcome") if assessment is not None else None,
        "synth_status": _synth_status(synth_meta),
        "failure_class": failure_class,
        "scale_mismatch": scale_mismatch(assessment),
        "protocol_multiple": protocol_multiple(assessment),
        "matched_cells": matched_cells,
        "total_cells": len(cells),
        "tolerance_bands": _within_at_bands(cells),
        "model_calls": _int_meta(synth_meta, "model_calls"),
        "repairs_used": _int_meta(synth_meta, "repairs_used"),
        "total_input_tokens": _int_meta(synth_meta, "total_input_tokens"),
        "total_output_tokens": _int_meta(synth_meta, "total_output_tokens"),
        "synth_seconds": _float_meta(synth_meta, "synth_seconds"),
        "read_chunk_bytes": _int_meta(synth_meta, "read_chunk_bytes"),
        "arm": _str_meta(synth_meta, "arm"),
        "model": _str_meta(synth_meta, "model"),
        "exit_hint": exit_hint,
    }


def _within_at_bands(cells: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-draw closeness across bands: the frozen per-cell oracle tolerance,
    then each relative band in REPORT_BANDS. For each band, count scored cells
    within it and flag ``reproduced_within`` when ALL cells (of the draw's
    total) land inside. Recomputed from saved values -- the frozen oracle is
    untouched (ADR-0006)."""
    total = len(cells)
    scored = [
        (a, o, cell.get("tolerance"))
        for cell in cells
        if (a := _numeric(cell.get("agent_value"))) is not None
        and (o := _numeric(cell.get("oracle_value"))) is not None
    ]
    out: dict[str, dict[str, Any]] = {}
    frozen = sum(
        1 for a, o, t in scored if (tv := _numeric(t)) is not None and abs(a - o) <= tv
    )
    out["frozen"] = {
        "within": frozen,
        "of": total,
        "reproduced_within": total > 0 and frozen == total,
    }
    for band in REPORT_BANDS:
        within = sum(1 for a, o, _ in scored if abs(a - o) <= band * abs(o))
        out[f"{band:.2f}"] = {
            "within": within,
            "of": total,
            "reproduced_within": total > 0 and within == total,
        }
    return out


def _per_cell(draw_dirs: Sequence[Path]) -> dict[str, dict[str, Any]]:
    cells: dict[str, dict[str, Any]] = {}
    for draw_dir in draw_dirs:
        assessment = _load_json_object(draw_dir / ASSESSMENT_NAME)
        for cell in _cells(assessment):
            name = cell.get("name")
            if not isinstance(name, str):
                continue
            slot = cells.setdefault(name, {"matched": 0, "of": 0, "values": []})
            slot["of"] += 1
            if cell.get("within_paper") is True:
                slot["matched"] += 1
            if (value := _numeric(cell.get("agent_value"))) is not None:
                slot["values"].append(value)
    return cells


def build_summary(
    work_root: Path,
    *,
    k: int,
    dirs: Sequence[str] | None = None,
) -> dict[str, Any]:
    draw_dirs = _draw_dirs(work_root, dirs)
    draws = [_draw_row(draw_dir) for draw_dir in draw_dirs]
    outcome_counts = Counter(
        row["outcome"] for row in draws if isinstance(row["outcome"], str)
    )
    class_counts = Counter(str(row["failure_class"]) for row in draws)
    reproduced = outcome_counts.get("reproducible", 0)
    band_labels = ["frozen", *(f"{b:.2f}" for b in REPORT_BANDS)]
    tolerance_curve = {
        label: {
            "reproduced_within": sum(
                1
                for row in draws
                if row.get("tolerance_bands", {})
                .get(label, {})
                .get("reproduced_within")
            ),
            "of": len(draws),
        }
        for label in band_labels
    }
    summary = {
        "schema": SUMMARY_SCHEMA,
        "k": k,
        "draw_dirs": [str(path) for path in draw_dirs],
        "draws": draws,
        "aggregate": {
            "outcomes": dict(sorted(outcome_counts.items())),
            "failure_classes": dict(sorted(class_counts.items())),
            "reproduced_any": reproduced > 0,
            "reproduced_fraction": reproduced / len(draws) if draws else 0.0,
            # Cell-closeness curve: draws with ALL scored cells within each band.
            # NOTE the frozen entry counts cells-within, which is necessary but
            # not sufficient for the "reproducible" VERDICT (that also needs the
            # structural + anti-hardcode guards); use reproduced_fraction for the
            # verdict and tolerance_curve for closeness.
            "tolerance_curve": tolerance_curve,
            "per_cell": _per_cell(draw_dirs),
        },
    }
    return summary


def _print_table(summary: Mapping[str, Any]) -> None:
    draws = summary.get("draws")
    if isinstance(draws, list):
        print("draw\toutcome\tclass\tmatched/total\texit")
        for row in draws:
            if not isinstance(row, Mapping):
                continue
            matched = f"{row.get('matched_cells', 0)}/{row.get('total_cells', 0)}"
            print(
                f"{Path(str(row.get('dir'))).name}\t{row.get('outcome')}\t"
                f"{row.get('failure_class')}\t{matched}\t{row.get('exit_hint')}"
            )
    aggregate = summary.get("aggregate")
    if isinstance(aggregate, Mapping):
        print(f"outcomes\t{aggregate.get('outcomes', {})}")
        print(f"failure_classes\t{aggregate.get('failure_classes', {})}")
        curve = aggregate.get("tolerance_curve")
        if isinstance(curve, Mapping):
            cells = "  ".join(
                f"{label}:{v.get('reproduced_within', 0)}/{v.get('of', 0)}"
                for label, v in curve.items()
                if isinstance(v, Mapping)
            )
            print(f"reproduced_within (all cells)\t{cells}")


def write_report(work_root: Path, *, k: int, dirs: Sequence[str] | None = None) -> int:
    work_root.mkdir(parents=True, exist_ok=True)
    summary = build_summary(work_root, k=k, dirs=dirs)
    (work_root / "replicates_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _print_table(summary)
    return 0


def _passthrough(args: argparse.Namespace) -> list[str]:
    passthrough = list(args.passthrough)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    if any(item == "--work" or item.startswith("--work=") for item in passthrough):
        raise SystemExit("replicate owns draw work dirs; do not pass --work")
    return passthrough


def run_mode(args: argparse.Namespace, *, runner: Runner | None = None) -> int:
    if args.k is None or args.k < 1:
        raise SystemExit("--k must be a positive integer unless --report-only is set")
    passthrough = _passthrough(args)
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    run = _run_subprocess if runner is None else runner
    for index in range(args.start_index, args.start_index + args.k):
        draw_dir = work_root / f"r{index:02d}"
        if (draw_dir / ASSESSMENT_NAME).is_file():
            continue
        draw_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "ara_step2",
            "synth",
            *passthrough,
            "--work",
            str(draw_dir),
        ]
        result = run(cmd)
        (draw_dir / REPLICATE_META_NAME).write_text(
            json.dumps(
                {
                    "command": cmd,
                    "exit_returncode": result.returncode,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return write_report(work_root, k=args.k)


def report_only(args: argparse.Namespace) -> int:
    work_root = Path(args.work_root)
    dirs = list(args.dirs) if args.dirs else None
    return write_report(work_root, k=len(_draw_dirs(work_root, dirs)), dirs=dirs)


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    rep = subparsers.add_parser(
        "replicate",
        help="run or aggregate K independent synth draws",
        description=(
            "Run K synth draws sequentially, or aggregate existing draw dirs into "
            "replicates_summary.json."
        ),
    )
    rep.add_argument("--k", type=int, default=None, help="number of draws to run")
    rep.add_argument("--work-root", required=True, help="root containing draw dirs")
    rep.add_argument("--start-index", type=int, default=1, help="first rNN index")
    rep.add_argument(
        "--report-only", action="store_true", help="aggregate existing dirs only"
    )
    rep.add_argument(
        "--dirs",
        nargs="*",
        default=None,
        help="explicit draw dirs for report-only mode, including non-rNN names",
    )
    rep.add_argument("passthrough", nargs=argparse.REMAINDER)


def main(args: argparse.Namespace, *, runner: Runner | None = None) -> int:
    if args.report_only:
        if args.passthrough:
            raise SystemExit("report-only does not accept synth passthrough args")
        return report_only(args)
    if args.dirs:
        raise SystemExit("--dirs is only valid with --report-only")
    return run_mode(args, runner=runner)
