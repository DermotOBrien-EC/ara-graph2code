"""Validate + canonicalize the A3 records an executed module emitted, then match
them to the oracle's cells.

This is an anti-gaming boundary (plan A3): a "reproduced" verdict must rest on
well-formed, unique, finite, computed records. So validation rejects, wholesale,
any record set that is: not a list, over the record cap, missing required keys,
carrying unexpected keys, wrongly typed, non-finite, or duplicated on the
canonical ``(dataset, horizon, metric, scale)`` key. Nothing here imports numpy/
pandas/sklearn, so the core harness tests stay dependency-free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Mirrors results.schema.json (kept in sync by test_schema_matches_validator).
RECORD_KEYS = frozenset({"dataset", "horizon", "metric", "scale", "value"})
MAX_RECORDS = 64

CanonKey = tuple[str, int, str, str]


@dataclass(frozen=True)
class ValidatedRecords:
    """Records that passed A3 validation, keyed by their canonical identity."""

    by_key: dict[CanonKey, float]
    errors: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class CellComparison:
    """One oracle cell lined up against the agent's value for it (or None)."""

    name: str
    key: CanonKey
    oracle_value: float
    tolerance: float
    agent_value: float | None
    authors_repo_value: float | None
    spec_flaw: bool


@dataclass(frozen=True)
class Comparison:
    """Full match of a validated record set against the oracle's cells."""

    cells: list[CellComparison]
    validation_errors: list[str]
    missing_cells: list[str]  # oracle cells with no matching record
    extra_record_keys: list[CanonKey]  # records not named by any oracle cell
    record_values: dict[CanonKey, float]  # validated record values by key

    @property
    def structurally_ok(self) -> bool:
        """No validation errors and every oracle cell present.

        Extra records (valid records whose key no oracle cell names) are
        REPORTED but do not block: the brief must not pre-select targets (plan
        A5i), so an agent that reproduces more of the paper's table than the
        oracle scores is evidence of breadth, not gaming — extras cannot
        influence any scored cell (matching is exact-key) and the record cap +
        duplicate rejection still bound them. M0 originally counted extras as
        a structural failure; relaxed at M1 when the live brief made the
        conflict concrete.
        """
        return not self.validation_errors and not self.missing_cells


def canonical_key(rec: dict[str, Any]) -> CanonKey:
    return (rec["dataset"], int(rec["horizon"]), rec["metric"], rec["scale"])


def _is_finite_number(val: Any) -> bool:
    # bool is an int subclass; a JSON true/false must not pass as 1/0.
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        # Records are untrusted module output and json.loads yields
        # arbitrary-precision ints: math.isfinite AND the later float()
        # coercion raise OverflowError past ~1.8e308, so a 400-digit "value"
        # must be rejected as non-finite, not crash the assessment (M4
        # red-team, generalized from extract_oracle's copy).
        return math.isfinite(float(val))
    except OverflowError:
        return False


def validate_records(
    records: Any, *, max_records: int = MAX_RECORDS
) -> ValidatedRecords:
    """Validate the A3 record list; return the canonical-key -> value map + errors.

    A cap breach or a non-list is rejected wholesale (empty map) rather than
    partially accepted — spamming records must not dilute the assessment.
    """
    if not isinstance(records, list):
        return ValidatedRecords({}, ["records: not a JSON list"])
    if len(records) > max_records:
        return ValidatedRecords(
            {}, [f"too many records: {len(records)} > cap {max_records}"]
        )

    errors: list[str] = []
    by_key: dict[CanonKey, float] = {}
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append(f"[{i}] not a JSON object")
            continue
        keys = set(rec.keys())
        if missing := (RECORD_KEYS - keys):
            errors.append(f"[{i}] missing keys: {sorted(missing)}")
        if extra := (keys - RECORD_KEYS):
            errors.append(f"[{i}] unexpected keys: {sorted(extra)}")
        if missing or extra:
            continue
        if not (isinstance(rec["dataset"], str) and rec["dataset"]):
            errors.append(f"[{i}] dataset must be a non-empty string")
            continue
        if (
            isinstance(rec["horizon"], bool)
            or not isinstance(rec["horizon"], int)
            or rec["horizon"] < 1
        ):
            errors.append(f"[{i}] horizon must be an integer >= 1")
            continue
        if not (isinstance(rec["metric"], str) and rec["metric"]):
            errors.append(f"[{i}] metric must be a non-empty string")
            continue
        if not (isinstance(rec["scale"], str) and rec["scale"]):
            errors.append(f"[{i}] scale must be a non-empty string")
            continue
        if not _is_finite_number(rec["value"]):
            errors.append(f"[{i}] value must be a finite number")
            continue
        key = canonical_key(rec)
        if key in by_key:
            errors.append(f"[{i}] duplicate record for {key}")
            continue
        by_key[key] = float(rec["value"])
    return ValidatedRecords(by_key, errors)


def refuse_draft_oracle(oracle: dict[str, Any]) -> None:
    """Raise if ``oracle`` is an unpromoted extract-oracle draft (M4).

    ``extract-oracle`` writes a ``"_draft"`` marker; its PRESENCE — any
    value — means no human finished the review. The CLI loader refuses
    drafts with a path-rich message, but the library API is a run path too
    (Codex [high]: a caller can hand ``ExtractionResult.draft`` straight to
    ``assess``), so every oracle consumer that can influence a verdict calls
    this: ``compare_records``, ``assess``, ``assess_multi``, and staging's
    ``redaction_manifest_from_oracle``."""
    if "_draft" in oracle:
        raise ValueError(
            "unpromoted extract-oracle draft refused: review every value "
            "against the paper and DELETE the _draft key to promote it"
        )


def _cell_key(cell: dict[str, Any]) -> CanonKey:
    return (cell["dataset"], int(cell["horizon"]), cell["metric"], cell["scale"])


def compare_records(records: Any, oracle: dict[str, Any]) -> Comparison:
    """Validate ``records`` and line each oracle cell up against its value."""
    refuse_draft_oracle(oracle)
    validated = validate_records(records)
    cells_spec: dict[str, Any] = oracle["cells"]

    # Duplicate canonical identities under different cell NAMES would let one
    # emitted record be scored twice, double-weighting cell_score (Codex
    # [medium], M4 round 5: the extract-oracle draft validator rejects these,
    # but a promoted or hand-authored oracle reaches scoring unchecked —
    # every other malformed-oracle shape already fails here by exception;
    # duplicates were the one shape scored silently).
    seen_keys: dict[CanonKey, str] = {}
    for name, cell in cells_spec.items():
        key = _cell_key(cell)
        if key in seen_keys:
            raise ValueError(
                f"oracle cells {seen_keys[key]!r} and {name!r} share the same "
                f"(dataset, horizon, metric, scale) identity {key} — one "
                "record would be scored twice"
            )
        seen_keys[key] = name

    cells: list[CellComparison] = []
    matched_keys: set[CanonKey] = set()
    missing_cells: list[str] = []
    for name, cell in cells_spec.items():
        key = _cell_key(cell)
        agent_value = validated.by_key.get(key)
        if agent_value is None:
            missing_cells.append(name)
        else:
            matched_keys.add(key)
        spec_flaw = bool(cell.get("spec_flaw", {}).get("present", False))
        repo_val = cell.get("authors_repo_value")
        cells.append(
            CellComparison(
                name=name,
                key=key,
                oracle_value=float(cell["value"]),
                tolerance=float(cell["tolerance"]),
                agent_value=agent_value,
                authors_repo_value=None if repo_val is None else float(repo_val),
                spec_flaw=spec_flaw,
            )
        )

    extra = sorted(set(validated.by_key) - matched_keys)
    return Comparison(
        cells=cells,
        validation_errors=list(validated.errors),
        missing_cells=missing_cells,
        extra_record_keys=extra,
        record_values=dict(validated.by_key),
    )
