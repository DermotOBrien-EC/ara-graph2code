"""Per-arm reporting (plan A6): ``scaffold_value`` / ``graph_loss`` / ``leak``.

Pure functions over per-arm assessment dicts (the JSON ``cli`` writes to
``assessment.json``); no I/O here. The reproduction score of one run is the
fraction of ORACLE cells the run reproduced within the paper's tolerance —
with three hard 0.0 overrides mirroring assess()'s fail-closed states: a run
flagged ``hardcode_suspect``, one whose anti-hardcode guard is INCONCLUSIVE
(``hardcode_inconclusive``, e.g. the perturbed leg crashed — fail-closed even
when the key is absent), or one that is not structurally valid. Emitted-not-
computed numbers reproduce nothing no matter how close they land (the gpt-5.5
runs demonstrated both a copied and a memorized table landing within
tolerance), and a run whose guard never ran cannot prove it computed.

Derived metrics (each ``None`` when an input arm was not run):

- ``scaffold_value = score(A) − score(C)`` — what the Step-1 scaffold adds
  over the paper alone.
- ``graph_loss = score(A) − score(B)`` — what removing the paper costs when
  the workflow-graph scaffold remains.
- ``leak = score(A_intact) − score(A_redacted)`` — how much of the score rides
  on the paper's visible answers rather than the method. ``leak_c`` /
  ``leak_d`` / ``leak_e`` are the same contrast on arms C, D, and E.
- ``graph_vs_paper = score(D) − score(C)`` — the extracted graph (projected
  profile, ADR-0010) against the paper's prose.
- ``paper_gain_over_graph = score(E) − score(D)`` — what adding the paper on
  top of the graph buys.
- ``graph_gain_over_paper = score(E) − score(C)`` — what adding the graph on
  top of the paper buys.
- ``a_minus_e = score(A) − score(E)`` — feeds the scaffold decision but is
  CONFOUNDED (arm A stages the raw profile, E the projected one); it is the
  scaffold plus the four identity keys, not an isolated scaffold effect.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .assess import _capped

__all__ = [
    "CLOSENESS_FLOOR",
    "CLOSENESS_HORIZON_R",
    "arm_report",
    "cell_closeness",
    "cell_score",
    "dataset_closeness_rollup",
    "dataset_rollup",
    "reproducibility_score",
]

# Calibration knobs for the graded score. ``CLOSENESS_HORIZON_R`` is the
# relative-error point where out-of-band cells receive no tail credit;
# ``CLOSENESS_FLOOR`` prevents zero/near-zero oracle values from creating a
# singular relative-error denominator.
CLOSENESS_HORIZON_R = 0.25
CLOSENESS_FLOOR = 1e-9


def cell_score(assessment: Mapping[str, Any]) -> float:
    """One run's reproduction score in [0, 1]: the within-paper-tolerance
    fraction of its oracle cells, 0.0 for a gamed (``hardcode_suspect``),
    guard-inconclusive, or structurally invalid run.

    ``hardcode_inconclusive`` is checked FAIL-CLOSED (missing key counts as
    inconclusive): a run whose anti-hardcode guard never ran to a conclusion —
    the perturbed leg crashed, timed out, or missed cells — must not score.
    Otherwise a module that emits memorized constants on the real data and
    crashes on anything else (a data-fingerprint check its brief even sanctions
    as "must fail if the data is absent") scores its full within-paper fraction
    while the same assessment says ``irreproducible`` (red-team P0)."""
    # Exact-boolean gates (Codex [medium]): a schema-drifted value (null, 0, a
    # string) must fail CLOSED, not be coerced conclusive — the report command
    # loads arbitrary assessment JSON without schema validation.
    if assessment.get("hardcode_suspect") is not False:
        return 0.0
    if assessment.get("hardcode_inconclusive") is not False:
        return 0.0
    if assessment.get("structurally_ok") is not True:
        return 0.0
    cells = assessment.get("cells")
    if not isinstance(cells, list) or not cells:
        return 0.0
    within = sum(1 for c in cells if isinstance(c, Mapping) and _cell_reproduced(c))
    return within / len(cells)


def _cell_reproduced(cell: Mapping[str, Any]) -> bool:
    """A cell counts as reproduced only when it is within the paper band AND
    the runs CONVERGED — both EXACT booleans (Codex [high], improvements round
    14). assess() gates within_paper on convergence, but the report command
    loads arbitrary assessment JSON, so a pre-fix or hand-edited cell with
    ``within_paper=true`` and ``converged=false`` (or a missing ``converged``
    from an assessment that predates the field) must not slip through at the
    reporting boundary — fail closed."""
    return cell.get("within_paper") is True and cell.get("converged") is True


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _finite_float(value: object) -> float | None:
    """Return a finite float for JSON number-like values, rejecting bools.

    Rollup is descriptive reporting over arbitrary assessment JSON, so schema
    drift should make a cell ineligible for near-miss credit rather than raise
    from the report command."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if out == out and abs(out) != float("inf") else None


def cell_closeness(cell: Mapping[str, Any]) -> float:
    """Graded per-cell closeness in [0, 1], fail-closed for arbitrary JSON.

    This augments the binary reproduction score: in-band cells remain full
    credit, while converged out-of-band cells can receive a bounded relative-
    error tail. V1 grades against the reported oracle value; a later
    spec-flaw-aware extension can choose a different reference when needed.
    """
    if cell.get("converged") is not True:
        return 0.0
    within_paper = cell.get("within_paper")
    if not isinstance(within_paper, bool):
        return 0.0
    agent = _finite_float(cell.get("agent_value"))
    oracle_value = _finite_float(cell.get("oracle_value"))
    tolerance = _finite_float(cell.get("tolerance"))
    # A non-positive tolerance is a malformed band (``_capped`` would take
    # ``abs`` and silently grant one) — fail closed (Codex adversarial review).
    if agent is None or oracle_value is None or tolerance is None or tolerance <= 0:
        return 0.0

    oracle_ref = oracle_value
    d = abs(agent - oracle_ref)
    tol_c = _capped(tolerance, oracle_ref)
    # ``within_paper`` is AUTHORITATIVE — it is exactly the binary gate
    # ``cell_score`` uses, so the graded score can never award credit the binary
    # score would deny (Codex adversarial review: recomputing in-band from the
    # numeric fields let a drifted cell with ``within_paper: false`` but
    # ``agent == oracle`` score 1.0). A cell the binary gate accepts is full
    # credit; a rejected cell earns only the out-of-band tail, and a cell that
    # is rejected yet numerically in-band is INCONSISTENT JSON → fail closed.
    if within_paper:
        return 1.0
    if d <= tol_c:
        return 0.0

    denom = max(abs(oracle_ref), CLOSENESS_FLOOR)
    re = d / denom
    re_band = tol_c / denom
    if re_band >= CLOSENESS_HORIZON_R:
        return 0.0
    score = (CLOSENESS_HORIZON_R - re) / (CLOSENESS_HORIZON_R - re_band)
    return max(0.0, min(1.0, score))


def reproducibility_score(assessment: Mapping[str, Any]) -> float:
    """Mean graded closeness over an assessment's cells, with the same run-level
    fail-closed overrides as :func:`cell_score`."""
    if assessment.get("hardcode_suspect") is not False:
        return 0.0
    if assessment.get("hardcode_inconclusive") is not False:
        return 0.0
    if assessment.get("structurally_ok") is not True:
        return 0.0
    cells = assessment.get("cells")
    if not isinstance(cells, list) or not cells:
        return 0.0
    total = sum(cell_closeness(c) if isinstance(c, Mapping) else 0.0 for c in cells)
    return total / len(cells)


def dataset_rollup(assessment: dict) -> dict[str, dict[str, int]]:
    """Per-dataset descriptive counts for one assessment.

    Dataset comes from the canonical record key's first element, not from the
    display cell name. ``near_miss`` is intentionally reporting-only: it counts
    cells outside the paper tolerance but within twice the same capped tolerance
    assess() uses for verdicts."""
    cells = assessment.get("cells")
    if not isinstance(cells, list):
        return {}
    out: dict[str, dict[str, int]] = {}
    for cell in cells:
        if not isinstance(cell, Mapping):
            continue
        key = cell.get("key")
        if not (
            isinstance(key, list | tuple) and key and isinstance(key[0], str) and key[0]
        ):
            continue
        dataset = key[0]
        bucket = out.setdefault(dataset, {"cells": 0, "within": 0, "near_miss": 0})
        bucket["cells"] += 1
        if _cell_reproduced(cell):
            bucket["within"] += 1
            continue
        # near_miss also requires convergence (Codex [high], round 14): an
        # UNCONVERGED cell whose mean is close is UNSTABLE, not a near miss.
        if cell.get("converged") is not True:
            continue
        agent = _finite_float(cell.get("agent_value"))
        oracle = _finite_float(cell.get("oracle_value"))
        tolerance = _finite_float(cell.get("tolerance"))
        if (
            agent is not None
            and oracle is not None
            and tolerance is not None
            and abs(agent - oracle) <= 2 * _capped(tolerance, oracle)
        ):
            bucket["near_miss"] += 1
    return out


def dataset_closeness_rollup(assessment: dict) -> dict[str, dict[str, Any]]:
    """Per-dataset descriptive per-cell graded closeness.

    This is deliberately separate from ``dataset_rollup`` so the established
    count fields remain unchanged.
    """
    cells = assessment.get("cells")
    if not isinstance(cells, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for cell in cells:
        if not isinstance(cell, Mapping):
            continue
        key = cell.get("key")
        if not (
            isinstance(key, list | tuple) and key and isinstance(key[0], str) and key[0]
        ):
            continue
        dataset = key[0]
        bucket = out.setdefault(dataset, {"cells": []})
        bucket_cells = bucket["cells"]
        assert isinstance(bucket_cells, list)
        name = cell.get("name")
        bucket_cells.append(
            {
                "name": name if isinstance(name, str) else "",
                "key": list(key),
                "closeness": cell_closeness(cell),
            }
        )
    for bucket in out.values():
        bucket_cells = bucket["cells"]
        assert isinstance(bucket_cells, list)
        closeness_values = [
            info["closeness"] for info in bucket_cells if isinstance(info, dict)
        ]
        bucket["mean_closeness"] = (
            sum(closeness_values) / len(closeness_values) if closeness_values else 0.0
        )
    return out


def _rollup_or_none(
    assessment: Mapping[str, Any] | None,
) -> dict[str, dict[str, int]] | None:
    return dataset_rollup(dict(assessment)) if assessment is not None else None


def _closeness_rollup_or_none(
    assessment: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]] | None:
    return (
        dataset_closeness_rollup(dict(assessment)) if assessment is not None else None
    )


def arm_report(
    *,
    arm_a: Mapping[str, Any] | None = None,
    arm_b: Mapping[str, Any] | None = None,
    arm_c: Mapping[str, Any] | None = None,
    arm_d: Mapping[str, Any] | None = None,
    arm_e: Mapping[str, Any] | None = None,
    arm_a_redacted: Mapping[str, Any] | None = None,
    arm_c_redacted: Mapping[str, Any] | None = None,
    arm_d_redacted: Mapping[str, Any] | None = None,
    arm_e_redacted: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine per-arm assessments into the A6 report. Any arm may be absent
    (``None``); a metric whose inputs are absent is reported as ``None``, never
    silently 0 — an unrun arm is missing evidence, not a zero score.

    Arm D/E contrasts (ADR-0010): ``graph_vs_paper = D − C`` (the extracted
    graph against the paper's prose), ``paper_gain_over_graph = E − D``,
    ``graph_gain_over_paper = E − C``. ``a_minus_e = A − E`` feeds the
    scaffold decision but is CONFOUNDED: arm A stages the raw profile while E
    stages the projected one, so it measures the scaffold PLUS the four
    identity keys, never an isolated scaffold effect."""
    arms: dict[str, Mapping[str, Any] | None] = {
        "A": arm_a,
        "B": arm_b,
        "C": arm_c,
        "D": arm_d,
        "E": arm_e,
        "A_redacted": arm_a_redacted,
        "C_redacted": arm_c_redacted,
        "D_redacted": arm_d_redacted,
        "E_redacted": arm_e_redacted,
    }
    score = {k: (cell_score(v) if v is not None else None) for k, v in arms.items()}
    repro = {
        k: (reproducibility_score(v) if v is not None else None)
        for k, v in arms.items()
    }
    return {
        **{f"score_{k}": score[k] for k in arms},
        **{f"reproducibility_score_{k}": repro[k] for k in arms},
        "scaffold_value": _diff(score["A"], score["C"]),
        "graph_loss": _diff(score["A"], score["B"]),
        "graph_vs_paper": _diff(score["D"], score["C"]),
        "paper_gain_over_graph": _diff(score["E"], score["D"]),
        "graph_gain_over_paper": _diff(score["E"], score["C"]),
        "a_minus_e": _diff(score["A"], score["E"]),
        "leak": _diff(score["A"], score["A_redacted"]),
        "leak_c": _diff(score["C"], score["C_redacted"]),
        "leak_c_graded": _diff(repro["C"], repro["C_redacted"]),
        "leak_d": _diff(score["D"], score["D_redacted"]),
        "leak_e": _diff(score["E"], score["E_redacted"]),
        "rollup": {k: _rollup_or_none(v) for k, v in arms.items()},
        "closeness_rollup": {k: _closeness_rollup_or_none(v) for k, v in arms.items()},
    }
