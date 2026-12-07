"""``ara-step2 extract-oracle``: draft an oracle from the paper text (M4).

This is a HOST-side TRUSTED step, run by the operator BEFORE any assessment:
the model reads the paper and proposes the oracle's cells (values/tolerances
by method class). Nothing here crosses the contamination boundary — the
paper text is the operator's own input, the reply is written to
``oracle.draft.json`` on the host, and no staged surface is involved. Because
the call is TOOLLESS chat, ``reasoning_effort`` IS usable here (Chat
Completions only rejects it alongside function tools).

The draft is NEVER auto-consumed, enforced three ways:

* the output path may never be named ``oracle.json`` (the CLI refuses,
  casefolded — APFS is case-insensitive),
* the draft carries a top-level ``"_draft": true`` marker that the run
  path's CLI oracle loader refuses outright — so promotion is not a rename:
  a human must review every value against the paper and DELETE the marker,
* and the library API is gated too (Codex, M4 round 1):
  ``compare.refuse_draft_oracle`` fires inside ``compare_records`` /
  ``assess`` / ``assess_multi`` / ``redaction_manifest_from_oracle``, so an
  in-process caller handing ``ExtractionResult.draft`` straight to the
  scoring API is refused as well.

Validation is fail-closed and mirrors ``compare``'s A3 discipline (exact
cell keys, bool-is-not-int, finite numbers, positive tolerances, cell cap).
A tolerance above ``TOLERANCE_CAP_FRACTION`` of ``|value|`` is clamped with a
recorded warning — an over-wide band would score noise as reproduced (plan
A7: tolerances are independent and CAPPED) — and a cell whose value admits
NO relative cap (0.0 / subnormal underflow) is rejected outright rather than
carrying the model's tolerance uncapped. The slice-(b) method-class detector
cross-checks the model's ``method_class``; a confident disagreement becomes
a warning in the draft's provenance for the reviewing human.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from .method_class import detect_method_class, detection_dict
from .model_client import ModelClient

DRAFT_NAME = "oracle.draft.json"
DRAFT_MARKER = "_draft"
MAX_PAPER_CHARS = 600_000
MAX_CELLS = 64
TOLERANCE_CAP_FRACTION = 0.10

CELL_KEYS = frozenset({"dataset", "horizon", "metric", "scale", "value", "tolerance"})

PROMOTE_NOTE = (
    "review every value and tolerance against the paper, add 'imports' if the "
    "method needs packages beyond the closed-form stack, then DELETE the "
    "_draft key and save as oracle.json. Calibrate promoted tolerances per "
    "docs/adr/0006-tolerance-calibration.md"
)

EXTRACTION_SYSTEM_PROMPT = """\
You extract a SCORING ORACLE from a scientific paper's text for a
reproducibility harness. Reply with STRICT JSON only — a single JSON object,
no prose, no markdown fences.

Schema:
{
  "paper_id": "<arXiv:XXXX.XXXXX or DOI if stated in the text, else null>",
  "method": "<the single proposed method/variant every cell comes from>",
  "method_class": "deterministic" | "stochastic",
  "cells": {
    "<Dataset>_h<horizon>": {
      "dataset": "<dataset name as reported>",
      "horizon": <forecast horizon as an integer; use 1 if the task has no horizon>,
      "metric": "<lowercase metric name, e.g. mse, mae>",
      "scale": "<data scale the metric is computed on, e.g. standardized>",
      "value": <the reported number, copied exactly>,
      "tolerance": <acceptance band, see rules>
    }
  }
}

Rules:
- Score ONLY the paper's PROPOSED method — never a baseline, an ablation, or
  a cited competitor's numbers.
- If the paper proposes a FAMILY of variants, pick the ONE variant the paper
  headlines as its main contribution, name it in "method", and take EVERY
  cell from that variant's column. Never mix variants across cells (no
  best-of-family cherry-picking — no single method could reproduce that).
- method_class is "deterministic" for closed-form/analytic methods (no
  iterative stochastic training) and "stochastic" for methods trained with
  randomness (SGD-family optimizers, random initialization, dropout).
- Copy values EXACTLY as reported in the primary results table. Never
  average, round, or convert them.
- tolerance: deterministic -> about 1% of |value| (near-exact);
  stochastic -> a seed-to-seed band of 2-5% of |value|, using the paper's
  own reported variance when it states one.
- At most 64 cells; prefer the primary benchmark table's headline cells.
"""


@dataclass
class ExtractionResult:
    """The draft (ok=True) or a classified failure (ok=False); never raises."""

    ok: bool
    draft: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    model_calls: int = 0
    error: str | None = None


def build_messages(paper_text: str, paper_id: str | None) -> list[dict[str, Any]]:
    hint = f"Expected paper id: {paper_id}\n\n" if paper_id else ""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": f"{hint}PAPER TEXT:\n\n{paper_text}"},
    ]


def _strip_fence(content: str) -> str:
    """Remove exactly one wrapping ``` / ```json fence, else return as-is.

    Plain string ops, no regex: the reply is untrusted model output, and a
    backtracking fence pattern is quadratic on an unclosed fence followed by
    a long whitespace run (red-team P2)."""
    text = content.strip()
    if not text.startswith("```"):
        return content
    lines = text.splitlines()
    if (
        len(lines) >= 2
        and lines[0].strip() in ("```", "```json")
        and lines[-1].strip() == "```"
    ):
        return "\n".join(lines[1:-1])
    return content


def parse_reply(content: str) -> Any:
    """Model reply -> parsed JSON; raises ValueError with the reason.

    Tolerates exactly one wrapping markdown fence (models add them despite
    instructions); anything else must be the bare JSON object."""
    try:
        return json.loads(_strip_fence(content))
    except (json.JSONDecodeError, RecursionError) as e:
        raise ValueError(f"reply is not valid JSON: {type(e).__name__}") from e


def _is_finite_number(val: Any) -> bool:
    # bool is an int subclass; a JSON true/false must not pass as 1/0.
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        # json.loads yields arbitrary-precision ints; math.isfinite AND the
        # later float() coercion both raise OverflowError past ~1.8e308, so a
        # hallucinated 400-digit value must be classified as non-finite here,
        # not crash the never-raises path (red-team P1).
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _validate_cell(name: str, cell: Any, warnings: list[str]) -> dict[str, Any]:
    """One extracted cell -> the oracle cell shape; raises ValueError."""
    if not (isinstance(name, str) and name):
        raise ValueError("cell name must be a non-empty string")
    if not isinstance(cell, dict):
        raise ValueError(f"cell {name!r}: not an object")
    keys = set(cell.keys())
    if missing := (CELL_KEYS - keys):
        raise ValueError(f"cell {name!r}: missing keys {sorted(missing)}")
    if extra := (keys - CELL_KEYS):
        raise ValueError(f"cell {name!r}: unexpected keys {sorted(extra)}")
    if not (isinstance(cell["dataset"], str) and cell["dataset"]):
        raise ValueError(f"cell {name!r}: dataset must be a non-empty string")
    if (
        isinstance(cell["horizon"], bool)
        or not isinstance(cell["horizon"], int)
        or cell["horizon"] < 1
    ):
        raise ValueError(f"cell {name!r}: horizon must be an integer >= 1")
    if not (isinstance(cell["metric"], str) and cell["metric"]):
        raise ValueError(f"cell {name!r}: metric must be a non-empty string")
    if not (isinstance(cell["scale"], str) and cell["scale"]):
        raise ValueError(f"cell {name!r}: scale must be a non-empty string")
    if not _is_finite_number(cell["value"]):
        raise ValueError(f"cell {name!r}: value must be a finite number")
    if not _is_finite_number(cell["tolerance"]) or cell["tolerance"] <= 0:
        raise ValueError(f"cell {name!r}: tolerance must be a finite number > 0")

    value = float(cell["value"])
    tolerance = float(cell["tolerance"])
    # Significant digits, NOT decimal places (red-team P2): round(x, 12)
    # collapses to 0.0 for |value| < 5e-12, which would "clamp" a compliant
    # tolerance to a zero band no run could ever satisfy. %.12g keeps any
    # nonzero cap nonzero (and still avoids 0.043900000000000004 artifacts).
    cap = float(f"{abs(value) * TOLERANCE_CAP_FRACTION:.12g}")
    if cap == 0.0:
        # value == 0.0, or |value| so subnormal the product underflowed: no
        # relative cap exists, so the model's tolerance would enter the draft
        # UNCAPPED (Codex [high]: value 0 + tolerance 1e6 made a promotable
        # draft). Fail closed — such a cell must be authored by hand.
        raise ValueError(
            f"cell {name!r}: value {value} has no relative tolerance cap; "
            "author this cell by hand in the promoted oracle"
        )
    if tolerance > cap:
        warnings.append(
            f"cell {name!r}: proposed tolerance {tolerance} exceeds "
            f"{TOLERANCE_CAP_FRACTION:.0%} of |value| — clamped to {cap}"
        )
        tolerance = cap
    return {
        "dataset": cell["dataset"],
        "horizon": cell["horizon"],
        "metric": cell["metric"],
        "scale": cell["scale"],
        "value": value,
        "tolerance": tolerance,
        # Never model-proposed: a spec flaw is a human judgment (plan A7).
        "spec_flaw": {"present": False},
    }


def validate_extraction(
    obj: Any, *, paper_id_flag: str | None
) -> tuple[dict[str, Any], list[str]]:
    """Model JSON -> (draft body, warnings); raises ValueError on bad shape.

    The returned body is the promotable oracle shape (paper_id, method_class,
    requirements_lock, cells with spec_flaw) WITHOUT the draft markers —
    ``extract_oracle`` adds those."""
    warnings: list[str] = []
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    method_class = obj.get("method_class")
    if method_class not in ("deterministic", "stochastic"):
        raise ValueError(
            f"method_class must be 'deterministic' or 'stochastic', "
            f"got {method_class!r}"
        )
    cells = obj.get("cells")
    if not isinstance(cells, dict) or not cells:
        raise ValueError("cells must be a non-empty object")
    if len(cells) > MAX_CELLS:
        raise ValueError(f"too many cells: {len(cells)} > cap {MAX_CELLS}")

    model_id = obj.get("paper_id")
    if model_id is not None and not isinstance(model_id, str):
        warnings.append(f"model paper_id ignored (not a string): {model_id!r}")
        model_id = None
    paper_id = paper_id_flag or model_id
    if paper_id_flag and model_id and paper_id_flag != model_id:
        warnings.append(
            f"model extracted paper_id {model_id!r} but --paper-id says "
            f"{paper_id_flag!r}; keeping the flag"
        )
    if not paper_id:
        paper_id = "UNKNOWN"
        warnings.append("no paper_id from the flag or the text; set it by hand")

    method = obj.get("method")
    if not (isinstance(method, str) and method):
        method = None
        warnings.append(
            "model named no single proposed method/variant; check the cells "
            "all come from ONE column of the results table"
        )

    out_cells = {
        name: _validate_cell(name, cell, warnings) for name, cell in cells.items()
    }
    # Duplicate canonical keys under different cell NAMES would, once
    # promoted, double-count that key in cell_score's denominator and score
    # one record twice — compare.py rejects duplicate RECORDS but trusts the
    # oracle's cells, so the draft must reject them here (fail-closed; easy
    # for a human to miss among 30+ cells).
    by_key: dict[tuple[str, int, str, str], str] = {}
    for name, cell in out_cells.items():
        key = (cell["dataset"], cell["horizon"], cell["metric"], cell["scale"])
        if key in by_key:
            raise ValueError(
                f"cells {by_key[key]!r} and {name!r} share the same "
                f"(dataset, horizon, metric, scale) identity {key}"
            )
        by_key[key] = name
    if method_class == "stochastic":
        warnings.append(
            "stochastic draft has no 'imports': the brief defaults to the "
            "closed-form stack; add the method's packages (the DLinear fixture "
            "needed numpy/pandas/torch)"
        )
    body = {
        "paper_id": paper_id,
        "method_class": method_class,
        "requirements_lock": "requirements.lock",
        "cells": out_cells,
    }
    if method is not None:
        # Advisory for the reviewing human (and for pinning the brief's
        # method); the harness itself ignores unknown oracle keys. The first
        # live DLinear draft mixed the family's best-per-cell variants —
        # unreproducible by any single method — so the prompt now pins ONE
        # variant and names it here for the review.
        body["method"] = method
    return body, warnings


_RETRY_NUDGE = (
    "Your reply could not be used: {reason}. Reply again with ONLY the JSON "
    "object in the schema from the instructions — no prose, no fences."
)


def extract_oracle(
    client: ModelClient,
    paper_text: str,
    *,
    backend: str,
    paper_id: str | None = None,
    reasoning_effort: str | None = None,
    max_tokens: int | None = 16_384,
    timeout_s: float = 600.0,
) -> ExtractionResult:
    """One toolless extraction (plus at most one corrective retry) -> draft.

    Never raises: model/transport failures, unparseable replies, and shape
    violations all come back as ``ExtractionResult(ok=False, error=...)``
    with no draft. The retry exists because a fenced/prose-wrapped reply is
    the common failure and a full paid rerun would be wasteful; it is bounded
    at one."""
    if len(paper_text) > MAX_PAPER_CHARS:
        return ExtractionResult(
            ok=False,
            error=f"paper text too large ({len(paper_text)} chars > "
            f"{MAX_PAPER_CHARS}); trim it to the method + results sections",
        )
    detection = detect_method_class(paper_text)
    messages = build_messages(paper_text, paper_id)
    model_calls = 0
    reason = ""
    for _attempt in range(2):
        result = client.chat(
            messages,
            tools=None,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            reasoning_effort=reasoning_effort,
        )
        model_calls += 1
        if not result.ok:
            return ExtractionResult(
                ok=False,
                model_calls=model_calls,
                error=f"model call failed: {result.error}",
            )
        content = result.message.get("content")
        finish = result.finish_reason
        if finish is not None and finish != "stop":
            # length / content_filter / any non-stop reason: the completion
            # is INCOMPLETE by the server's own account, and truncated JSON
            # that still parses would become a promotable draft silently
            # missing cells (Codex [medium], round 2). Fail closed: nudge a
            # complete (smaller) re-emit; a second incomplete reply fails
            # the extraction.
            reason = (
                f"the completion was cut off before finishing "
                f"(finish_reason={finish}); emit the COMPLETE JSON object, "
                "with fewer, headline-only cells if you are running out of room"
            )
        elif not isinstance(content, str) or not content.strip():
            reason = "empty reply"
        else:
            try:
                body, warnings = validate_extraction(
                    parse_reply(content), paper_id_flag=paper_id
                )
            except ValueError as e:
                reason = str(e)
            else:
                if (
                    detection.proposal is not None
                    and detection.proposal != body["method_class"]
                ):
                    warnings.append(
                        f"method-class detector confidently proposes "
                        f"{detection.proposal!r} but the model extracted "
                        f"{body['method_class']!r} — resolve before promoting"
                    )
                if finish is None:
                    # Some local servers omit finish_reason entirely; the
                    # reply may still be fine, but completeness is then
                    # unverifiable — tell the reviewing human.
                    warnings.append(
                        "model reported no finish_reason — verify the draft "
                        "covers the paper's full results table"
                    )
                draft: dict[str, Any] = {
                    DRAFT_MARKER: True,
                    "_extraction": {
                        "backend": backend,
                        "model": client.model,
                        "reasoning_effort": reasoning_effort,
                        "model_calls": model_calls,
                        "finish_reason": finish,
                        "method_class_detector": detection_dict(detection),
                        "warnings": warnings,
                        "promote": PROMOTE_NOTE,
                    },
                }
                draft.update(body)
                return ExtractionResult(
                    ok=True, draft=draft, warnings=warnings, model_calls=model_calls
                )
        prior = content if isinstance(content, str) else ""
        messages = [
            *messages,
            {"role": "assistant", "content": prior},
            {"role": "user", "content": _RETRY_NUDGE.format(reason=reason)},
        ]
    return ExtractionResult(
        ok=False,
        model_calls=model_calls,
        error=f"extraction failed after retry: {reason}",
    )
