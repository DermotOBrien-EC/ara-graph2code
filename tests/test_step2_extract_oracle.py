"""M4 slice (c): host-side draft-oracle extraction (toolless chat).

The invariants under test: the draft is NEVER auto-consumed (may not be
written as oracle.json; the run path's loader refuses the _draft marker),
validation is fail-closed and mirrors compare's A3 discipline, tolerances
are capped, and the slice-(b) detector cross-checks the model's
method_class. All model traffic is faked at the Transport seam.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ara_step2.cli import _load_oracle, main
from ara_step2.extract_oracle import (
    MAX_CELLS,
    MAX_PAPER_CHARS,
    ExtractionResult,
    build_messages,
    extract_oracle,
    parse_reply,
    validate_extraction,
)
from ara_step2.model_client import ModelClient, TransportResponse

TRAINING_PAPER = (
    "We train for 10 epochs with the Adam optimizer, a learning rate of 1e-3 "
    "and a batch size of 32. Gradient descent converges after early stopping."
)

GOOD_EXTRACTION = {
    "paper_id": "arXiv:2205.13504",
    "method": "DLinear",
    "method_class": "stochastic",
    "cells": {
        "ETTh1_h96": {
            "dataset": "ETTh1",
            "horizon": 96,
            "metric": "mse",
            "scale": "standardized",
            "value": 0.375,
            "tolerance": 0.01,
        }
    },
}


# Omit the finish_reason KEY entirely — distinct from an explicit JSON null,
# which is a PRESENT drifted value the client must fail closed on.
OMIT_FINISH = object()


def _reply_body(content: str, finish_reason: Any = "stop") -> bytes:
    choice: dict[str, Any] = {"message": {"role": "assistant", "content": content}}
    if finish_reason is not OMIT_FINISH:
        choice["finish_reason"] = finish_reason
    return json.dumps(
        {
            "choices": [choice],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
    ).encode()


def _fake_client(
    *contents: str | tuple[str, Any],
) -> tuple[ModelClient, list[dict[str, Any]]]:
    """A client whose transport replies with each content in turn and records
    every request payload. An item may be ``(content, finish_reason)``;
    a bare string means ``finish_reason == "stop"``."""
    replies = [(c, "stop") if isinstance(c, str) else c for c in contents]
    seen: list[dict[str, Any]] = []

    def transport(
        url: str, body: bytes, headers: dict[str, str], timeout_s: float
    ) -> TransportResponse:
        seen.append(json.loads(body))
        content, finish = replies.pop(0)
        return TransportResponse(status=200, body=_reply_body(content, finish))

    return (
        ModelClient(base_url="https://api.test/v1", model="m", transport=transport),
        seen,
    )


def _extract(client: ModelClient, **kw: Any) -> ExtractionResult:
    kw.setdefault("backend", "frontier")
    return extract_oracle(client, TRAINING_PAPER, **kw)


# --- extraction ---------------------------------------------------------------


def test_happy_path_builds_promotable_draft() -> None:
    client, seen = _fake_client(json.dumps(GOOD_EXTRACTION))
    r = _extract(client, paper_id="arXiv:2205.13504", reasoning_effort="high")
    assert r.ok and r.draft is not None and r.model_calls == 1
    assert r.draft["_draft"] is True
    assert r.draft["paper_id"] == "arXiv:2205.13504"
    assert r.draft["method"] == "DLinear"
    assert r.draft["method_class"] == "stochastic"
    assert r.draft["requirements_lock"] == "requirements.lock"
    cell = r.draft["cells"]["ETTh1_h96"]
    assert cell["value"] == 0.375 and cell["tolerance"] == 0.01
    assert cell["spec_flaw"] == {"present": False}
    prov = r.draft["_extraction"]
    assert prov["model"] == "m" and prov["backend"] == "frontier"
    assert prov["method_class_detector"]["proposal"] == "stochastic"
    # Toolless chat: reasoning_effort goes on the wire, tools never do.
    assert seen[0]["reasoning_effort"] == "high"
    assert "tools" not in seen[0]


def test_fenced_reply_is_parsed() -> None:
    fenced = "```json\n" + json.dumps(GOOD_EXTRACTION) + "\n```"
    client, _ = _fake_client(fenced)
    r = _extract(client)
    assert r.ok and r.model_calls == 1


def test_garbage_then_valid_retries_once() -> None:
    client, seen = _fake_client("here you go!", json.dumps(GOOD_EXTRACTION))
    r = _extract(client)
    assert r.ok and r.model_calls == 2
    # The retry carries the nudge, not a fresh conversation.
    assert "could not be used" in seen[1]["messages"][-1]["content"]


def test_two_garbage_replies_fail_without_draft() -> None:
    client, _ = _fake_client("nope", "still nope")
    r = _extract(client)
    assert not r.ok and r.draft is None and r.model_calls == 2
    assert "not valid JSON" in (r.error or "")


def test_model_call_failure_is_classified() -> None:
    def transport(*a: Any) -> TransportResponse:
        return TransportResponse(status=0, body=b"", error="ConnectionRefusedError")

    client = ModelClient(base_url="https://api.test/v1", model="m", transport=transport)
    r = _extract(client)
    assert not r.ok and "model call failed" in (r.error or "")


def test_oversized_paper_refused_before_any_call() -> None:
    client, seen = _fake_client()
    r = extract_oracle(client, "x" * (MAX_PAPER_CHARS + 1), backend="frontier")
    assert not r.ok and "too large" in (r.error or "")
    assert not seen and r.model_calls == 0


def test_truncated_completion_is_retried_then_fails_closed() -> None:
    """Codex [medium], round 2: a length/content_filter completion whose
    content still parses must not become a promotable draft silently missing
    cells — nudge a complete re-emit, fail if it stays incomplete."""
    good = json.dumps(GOOD_EXTRACTION)
    client, seen = _fake_client((good, "length"), good)
    r = _extract(client)
    assert r.ok and r.model_calls == 2
    assert r.draft is not None and r.draft["_extraction"]["finish_reason"] == "stop"
    assert "cut off" in seen[1]["messages"][-1]["content"]

    client2, _ = _fake_client((good, "length"), (good, "content_filter"))
    r2 = _extract(client2)
    assert not r2.ok and r2.draft is None
    assert "cut off" in (r2.error or "")


def test_malformed_finish_reason_fails_closed_not_open() -> None:
    """Codex [medium], round 3: a present-but-non-string finish_reason
    (schema drift like ["length"]) must be treated as incomplete — NOT
    collapsed to None and accepted as 'server omitted the field'."""
    good = json.dumps(GOOD_EXTRACTION)
    client, seen = _fake_client((good, ["length"]), good)
    r = _extract(client)
    assert r.ok and r.model_calls == 2  # drifted reply retried, not accepted
    assert "cut off" in seen[1]["messages"][-1]["content"]

    client2, _ = _fake_client((good, ["length"]), (good, {"x": 1}))
    r2 = _extract(client2)
    assert not r2.ok and r2.draft is None
    assert "malformed" in (r2.error or "")


def test_explicit_null_finish_reason_fails_closed_as_present() -> None:
    """Codex [high], round 4: an explicit JSON null is a PRESENT drifted
    value (OpenAI's 'not finished yet' streaming state), not an omission —
    it must take the retry/fail path, never the tolerated-omission path."""
    good = json.dumps(GOOD_EXTRACTION)
    client, _ = _fake_client((good, None), good)
    r = _extract(client)
    assert r.ok and r.model_calls == 2  # null reply retried, not accepted

    client2, _ = _fake_client((good, None), (good, None))
    r2 = _extract(client2)
    assert not r2.ok and r2.draft is None
    assert "malformed:NoneType" in (r2.error or "")


def test_missing_finish_reason_warns_but_proceeds() -> None:
    """Some local servers omit finish_reason (the KEY, not a null value);
    the draft is still written but the reviewer is told completeness is
    unverifiable."""
    client, _ = _fake_client((json.dumps(GOOD_EXTRACTION), OMIT_FINISH))
    r = _extract(client)
    assert r.ok and r.draft is not None
    assert r.draft["_extraction"]["finish_reason"] is None
    assert any("no finish_reason" in w for w in r.warnings)


def test_detector_disagreement_becomes_warning() -> None:
    """Training-vocabulary paper + a model that claims deterministic ->
    the slice-(b) cross-check flags it for the reviewing human."""
    wrong = dict(GOOD_EXTRACTION, method_class="deterministic")
    client, _ = _fake_client(json.dumps(wrong))
    r = _extract(client)
    assert r.ok and r.draft is not None
    assert any("detector confidently proposes 'stochastic'" in w for w in r.warnings)


# --- validation ---------------------------------------------------------------


def _cells(**over: Any) -> dict[str, Any]:
    cell = dict(GOOD_EXTRACTION["cells"]["ETTh1_h96"], **over)
    return dict(GOOD_EXTRACTION, cells={"ETTh1_h96": cell})


@pytest.mark.parametrize(
    "bad, match",
    [
        ([], "not a JSON object"),
        (dict(GOOD_EXTRACTION, method_class="Stochastic"), "method_class"),
        (dict(GOOD_EXTRACTION, method_class=None), "method_class"),
        (dict(GOOD_EXTRACTION, cells={}), "non-empty"),
        (dict(GOOD_EXTRACTION, cells="x"), "non-empty"),
        (_cells(horizon=True), "horizon"),
        (_cells(horizon=0), "horizon"),
        (_cells(value="0.375"), "finite number"),
        (_cells(value=float("nan")), "finite number"),
        # json.loads yields arbitrary-precision ints; math.isfinite/float()
        # raise OverflowError past ~1.8e308 — must classify, never crash
        # the never-raises path (red-team P1).
        (_cells(value=10**400), "finite number"),
        (_cells(tolerance=10**400), "tolerance"),
        (_cells(tolerance=0), "tolerance"),
        (_cells(tolerance=-0.1), "tolerance"),
        (_cells(dataset=""), "dataset"),
        (_cells(extra_key=1), "unexpected keys"),
        (dict(GOOD_EXTRACTION, cells={"c": {"dataset": "d"}}), "missing keys"),
    ],
)
def test_validation_fails_closed(bad: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_extraction(bad, paper_id_flag=None)


def test_duplicate_canonical_cell_keys_rejected() -> None:
    """Two differently-named cells with one (dataset,horizon,metric,scale)
    identity would double-count in cell_score once promoted — reject."""
    cell = GOOD_EXTRACTION["cells"]["ETTh1_h96"]
    dup = dict(GOOD_EXTRACTION, cells={"a": dict(cell), "b": dict(cell, value=0.9)})
    with pytest.raises(ValueError, match="share the same"):
        validate_extraction(dup, paper_id_flag=None)


def test_cli_refuses_case_variant_oracle_json_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS APFS is case-insensitive: Oracle.JSON IS the run path's
    oracle.json, so the filename guard must be casefolded."""
    with pytest.raises(SystemExit, match="DRAFT"):
        _cli_extract(
            tmp_path,
            monkeypatch,
            json.dumps(GOOD_EXTRACTION),
            extra=["--out", str(tmp_path / "Oracle.JSON")],
        )
    assert not list(tmp_path.glob("*.JSON")) and not list(tmp_path.glob("*.json"))


def test_too_many_cells_rejected() -> None:
    cell = GOOD_EXTRACTION["cells"]["ETTh1_h96"]
    over = dict(
        GOOD_EXTRACTION, cells={f"c{i}": dict(cell) for i in range(MAX_CELLS + 1)}
    )
    with pytest.raises(ValueError, match="too many cells"):
        validate_extraction(over, paper_id_flag=None)


def test_wide_tolerance_is_clamped_with_warning() -> None:
    body, warnings = validate_extraction(_cells(tolerance=0.2), paper_id_flag=None)
    cell = body["cells"]["ETTh1_h96"]
    assert cell["tolerance"] == pytest.approx(0.0375)
    assert any("clamped" in w for w in warnings)


def test_zero_value_cell_rejected_uncappable() -> None:
    """Codex [high], M4 round 1: value 0 has no relative cap, so the model's
    tolerance (1e6!) would enter the draft UNCAPPED — reject the extraction;
    such a cell must be authored by hand."""
    for uncappable in (
        _cells(value=0.0, tolerance=1_000_000.0),
        _cells(value=0.0, tolerance=0.5),
        _cells(value=5e-324, tolerance=5e-324),  # subnormal: cap underflows
    ):
        with pytest.raises(ValueError, match="no relative tolerance cap"):
            validate_extraction(uncappable, paper_id_flag=None)


def test_tiny_value_keeps_compliant_tolerance_unclamped() -> None:
    """red-team P2: round(cap, 12) collapsed to 0.0 for |value| < 5e-12 and
    'clamped' a compliant tolerance to a zero band no run could satisfy; the
    cap is significant-digits now."""
    body, warnings = validate_extraction(
        _cells(value=3.2e-12, tolerance=3e-13), paper_id_flag=None
    )
    assert body["cells"]["ETTh1_h96"]["tolerance"] == 3e-13
    assert not any("clamped" in w for w in warnings)


def test_paper_id_flag_wins_over_model_with_warning() -> None:
    body, warnings = validate_extraction(
        GOOD_EXTRACTION, paper_id_flag="arXiv:9999.00001"
    )
    assert body["paper_id"] == "arXiv:9999.00001"
    assert any("keeping the flag" in w for w in warnings)


def test_missing_paper_id_everywhere_warns_unknown() -> None:
    body, warnings = validate_extraction(
        dict(GOOD_EXTRACTION, paper_id=None), paper_id_flag=None
    )
    assert body["paper_id"] == "UNKNOWN"
    assert any("set it by hand" in w for w in warnings)


def test_stochastic_draft_warns_about_imports() -> None:
    _, warnings = validate_extraction(GOOD_EXTRACTION, paper_id_flag=None)
    assert any("imports" in w for w in warnings)


def test_missing_or_junk_method_warns_and_is_omitted() -> None:
    """No single named variant -> the human is told to check for the
    best-of-family column mixing the first live DLinear draft produced."""
    for absent in (
        {k: v for k, v in GOOD_EXTRACTION.items() if k != "method"},
        dict(GOOD_EXTRACTION, method=7),
        dict(GOOD_EXTRACTION, method=""),
    ):
        body, warnings = validate_extraction(absent, paper_id_flag=None)
        assert "method" not in body
        assert any("no single proposed method" in w for w in warnings)


def test_parse_reply_rejects_non_json() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_reply("Sure! Here is the oracle: {...}")


def test_unclosed_fence_with_whitespace_run_fails_fast() -> None:
    """red-team P2: the old fence REGEX backtracked quadratically on an
    unclosed fence followed by a long whitespace run; the string-op strip
    must reject this in linear time (a hang here IS the failure)."""
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_reply("```json\n" + " " * 200_000)


def test_fence_variants() -> None:
    good = json.dumps(GOOD_EXTRACTION)
    assert parse_reply(f"```\n{good}\n```") == GOOD_EXTRACTION
    assert parse_reply(f"  ```json\n{good}\n```  \n") == GOOD_EXTRACTION
    with pytest.raises(ValueError):  # prose around the fence: not a wrapper
        parse_reply(f"Sure!\n```json\n{good}\n```")


def test_build_messages_carries_hint_and_paper() -> None:
    msgs = build_messages("PAPER BODY", "arXiv:1")
    assert msgs[0]["role"] == "system"
    assert "Expected paper id: arXiv:1" in msgs[1]["content"]
    assert "PAPER BODY" in msgs[1]["content"]


# --- never auto-consumed ------------------------------------------------------


def test_scoring_api_refuses_draft_oracle() -> None:
    """Codex [high], M4 round 1: the CLI loader is not the only run path —
    an in-process caller can hand ExtractionResult.draft straight to the
    public scoring API. Every oracle consumer that can influence a verdict
    must refuse the marker."""
    from ara_step2.assess import assess, assess_multi
    from ara_step2.compare import compare_records
    from ara_step2.staging import redaction_manifest_from_oracle

    draft = {
        "_draft": True,
        "method_class": "stochastic",
        "cells": {
            "c": {
                "dataset": "d",
                "horizon": 1,
                "metric": "mse",
                "scale": "raw",
                "value": 1.0,
                "tolerance": 0.01,
                "spec_flaw": {"present": False},
            }
        },
    }
    with pytest.raises(ValueError, match="_draft"):
        compare_records([], draft)
    with pytest.raises(ValueError, match="_draft"):
        assess([], [], draft)
    with pytest.raises(ValueError, match="_draft"):
        assess_multi([[]], [[]], draft)
    with pytest.raises(ValueError, match="_draft"):
        assess_multi([], [], draft)  # degenerate zero-run path is gated too
    with pytest.raises(ValueError, match="_draft"):
        redaction_manifest_from_oracle(draft)


def test_load_oracle_refuses_any_draft_marker(tmp_path: Path) -> None:
    """Presence of _draft — with ANY value — blocks the run path; renaming
    the draft to oracle.json is not promotion."""
    for marker in (True, False, "promoted", None):
        p = tmp_path / "oracle.json"
        p.write_text(
            json.dumps({"_draft": marker, "method_class": "deterministic"}),
            encoding="utf-8",
        )
        with pytest.raises(SystemExit, match="_draft"):
            _load_oracle(p)


def test_run_path_refuses_renamed_draft(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "oracle.json").write_text(
        json.dumps({"_draft": True, "method_class": "stochastic", "cells": {}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="_draft"):
        main(["run", "--canned", str(fixture), "--data", str(tmp_path)])


def test_synth_refuses_draft_oracle_before_any_setup(tmp_path: Path) -> None:
    """The LIVE path is gated too (red-team: this site was unpinned — a
    refactor dropping _load_oracle only from _synth_cmd passed the suite).
    The refusal fires before staging, Docker checks, or any model client."""
    fixture = tmp_path / "fx"
    fixture.mkdir()
    (fixture / "oracle.json").write_text(
        json.dumps({"_draft": True, "method_class": "stochastic", "cells": {}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="_draft"):
        main(
            [
                "synth",
                "--fixture",
                str(fixture),
                "--arm",
                "C",
                "--paper-txt",
                str(fixture / "paper.txt"),
                "--data",
                str(tmp_path),
                "--backend",
                "local",
                "--base-url",
                "http://127.0.0.1:1",
                "--model",
                "m",
            ]
        )


def test_assess_refuses_draft_oracle(tmp_path: Path) -> None:
    oracle = tmp_path / "o.json"
    oracle.write_text(json.dumps({"_draft": True}), encoding="utf-8")
    results = tmp_path / "r.json"
    results.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="_draft"):
        main(["assess", "--results", str(results), "--oracle", str(oracle)])


# --- CLI ----------------------------------------------------------------------


def _cli_extract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *contents: str,
    extra: list[str] | None = None,
) -> tuple[int, Path]:
    paper = tmp_path / "paper.txt"
    paper.write_text(TRAINING_PAPER, encoding="utf-8")
    client, _ = _fake_client(*contents)
    monkeypatch.setattr(
        ModelClient, "for_backend", classmethod(lambda cls, *a, **k: client)
    )
    argv = [
        "extract-oracle",
        "--paper-txt",
        str(paper),
        "--base-url",
        "https://api.test/v1",
        "--model",
        "m",
        "--api-key-env",
        "K",
        *(extra or []),
    ]
    return main(argv), tmp_path / "oracle.draft.json"


def test_cli_writes_draft_next_to_paper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc, draft_path = _cli_extract(tmp_path, monkeypatch, json.dumps(GOOD_EXTRACTION))
    assert rc == 0 and draft_path.is_file()
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    assert draft["_draft"] is True
    assert "docs/adr/0006-tolerance-calibration.md" in draft["_extraction"]["promote"]
    summary = json.loads(capsys.readouterr().out)
    assert summary["draft"] == str(draft_path)
    assert summary["cells"] == 1
    # The written draft cannot feed a run without human promotion.
    with pytest.raises(SystemExit, match="_draft"):
        _load_oracle(draft_path)


def test_cli_reasoning_effort_none_omits_request_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = tmp_path / "paper.txt"
    paper.write_text(TRAINING_PAPER, encoding="utf-8")
    client, seen = _fake_client(json.dumps(GOOD_EXTRACTION))
    monkeypatch.setattr(
        ModelClient, "for_backend", classmethod(lambda cls, *a, **k: client)
    )

    rc = main(
        [
            "extract-oracle",
            "--paper-txt",
            str(paper),
            "--base-url",
            "https://api.test/v1",
            "--model",
            "m",
            "--api-key-env",
            "K",
            "--reasoning-effort",
            "none",
        ]
    )

    assert rc == 0
    assert "reasoning_effort" not in seen[0]


def test_cli_refuses_oracle_json_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="DRAFT"):
        _cli_extract(
            tmp_path,
            monkeypatch,
            json.dumps(GOOD_EXTRACTION),
            extra=["--out", str(tmp_path / "oracle.json")],
        )
    assert not (tmp_path / "oracle.json").exists()


def test_cli_failed_extraction_exits_without_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="extract-oracle"):
        _cli_extract(tmp_path, monkeypatch, "junk", "junk")
    assert not (tmp_path / "oracle.draft.json").exists()
