"""M4 slice (b): conservative method-class detection over paper text.

The heuristic PROPOSES; it never decides. The two acceptance fixtures pin the
calibration: DLinear (training vocabulary only) -> stochastic; the linear/OLS
paper (BOTH vocabularies — its point is trained-linear == closed-form) ->
abstain. The run path's explicit-declaration gate stays untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ara_step2.cli import main
from ara_step2.method_class import (
    DECLARE_EXPLICITLY,
    MethodClassDetection,
    detect_method_class,
    detection_dict,
    read_paper_text,
)

CLOSED_FORM_TEXT = """
We fit the model with ordinary least squares; the closed-form solution is
obtained via the normal equations. No training is required. The closed form
estimator is exact.
"""

TRAINING_TEXT = """
We train for 10 epochs with the Adam optimizer, a learning rate of 1e-3, and
a batch size of 32. Gradient descent converges after early stopping.
"""


def test_pure_closed_form_text_proposes_deterministic() -> None:
    d = detect_method_class(CLOSED_FORM_TEXT)
    assert d.proposal == "deterministic"
    assert not d.stochastic_evidence


def test_pure_training_text_proposes_stochastic() -> None:
    d = detect_method_class(TRAINING_TEXT)
    assert d.proposal == "stochastic"
    assert not d.deterministic_evidence


def test_single_family_is_not_enough() -> None:
    """One concept family alone (however often repeated) never proposes —
    a lone 'closed-form' mention could describe a baseline."""
    d = detect_method_class("closed-form " * 50)
    assert d.proposal is None
    assert DECLARE_EXPLICITLY in d.note


def test_one_hit_per_family_is_not_enough() -> None:
    """Two families but only two total hits stays under MIN_HITS."""
    d = detect_method_class("we use dropout and one epoch")
    assert d.proposal is None


def test_two_families_are_not_enough_baseline_vocabulary() -> None:
    """Codex [medium], M4 round 1: a closed-form paper whose related-work
    section mentions DL baselines could reach TWO stochastic families with
    zero deterministic ones — that must abstain, not confidently propose."""
    d = detect_method_class(
        "prior work applies neural networks; deep learning methods dominate "
        "recent benchmarks, and neural networks remain popular"
    )
    assert len(d.stochastic_evidence) == 2  # the scenario really has 2 families
    assert d.proposal is None
    assert DECLARE_EXPLICITLY in d.note


def test_mixed_vocabulary_abstains() -> None:
    d = detect_method_class(CLOSED_FORM_TEXT + TRAINING_TEXT)
    assert d.proposal is None
    assert "both vocabularies" in d.note


def test_empty_text_abstains() -> None:
    d = detect_method_class("")
    assert d.proposal is None
    assert DECLARE_EXPLICITLY in d.note


def test_word_boundaries_no_substring_hits() -> None:
    """'tools'/'controls' must not hit OLS; 'adamant' must not hit the
    optimizer family; 'epochal' must not hit epochs."""
    d = detect_method_class(
        "our tools and controls are adamant that this epochal work stands"
    )
    assert not d.deterministic_evidence
    assert not d.stochastic_evidence


def test_line_wrapped_and_hyphenated_phrases_match() -> None:
    """Extracted PDF text wraps and hyphenates phrases mid-line."""
    d = detect_method_class(
        "the closed-\nform solution of ordinary least\nsquares needs no training"
    )
    assert d.deterministic_evidence.get("closed-form") == 1
    assert d.deterministic_evidence.get("least-squares") == 1
    assert d.proposal == "deterministic"


def test_phrases_never_span_a_paragraph_break() -> None:
    """'...is closed.\\n\\nForm follows...' must not phantom-hit closed-form
    (red-team P3: the old joiner matched across any whitespace run)."""
    d = detect_method_class("the set is closed\n\nform follows function")
    assert not d.deterministic_evidence

    wrapped = detect_method_class("a closed\nform result")
    assert wrapped.deterministic_evidence.get("closed-form") == 1


def test_one_mention_counts_as_one_family() -> None:
    """'ordinary least squares' fires ONLY the least-squares family — a
    contained phrase listed in a second family would let one textual mention
    masquerade as two distinct concepts (red-team P2)."""
    d = detect_method_class(
        "we compare against ordinary least squares; "
        "ordinary least squares is the baseline"
    )
    assert d.proposal is None
    assert set(d.deterministic_evidence) == {"least-squares"}


def test_no_cross_family_phrase_containment() -> None:
    """Structural pin for the rule above, across BOTH vocabularies: no
    family's phrase may contain another family's phrase as a word sequence."""
    from ara_step2.method_class import _DETERMINISTIC_FAMILIES, _STOCHASTIC_FAMILIES

    all_phrases = [
        (side, family, tuple(phrase.split()))
        for side, families in (
            ("det", _DETERMINISTIC_FAMILIES),
            ("sto", _STOCHASTIC_FAMILIES),
        )
        for family, phrases in families.items()
        for phrase in phrases
    ]

    def contains(outer: tuple[str, ...], inner: tuple[str, ...]) -> bool:
        return any(
            outer[i : i + len(inner)] == inner
            for i in range(len(outer) - len(inner) + 1)
        )

    for side_a, fam_a, words_a in all_phrases:
        for side_b, fam_b, words_b in all_phrases:
            if fam_a != fam_b and contains(words_a, words_b):
                raise AssertionError(
                    f"{side_a}/{fam_a} phrase {' '.join(words_a)!r} contains "
                    f"{side_b}/{fam_b} phrase {' '.join(words_b)!r}: one "
                    "mention would count as two families"
                )


def test_read_paper_text_strips_nuls_and_decodes_utf16(tmp_path: Path) -> None:
    nul = tmp_path / "nul.txt"
    nul.write_bytes(b"we tr\x00ain for 5 epochs")
    assert "train for 5 epochs" in read_paper_text(nul)

    u16 = tmp_path / "u16.txt"
    u16.write_bytes(b"\xff\xfe" + "learning rate".encode("utf-16-le"))
    assert "learning rate" in read_paper_text(u16)

    u16be = tmp_path / "u16be.txt"
    u16be.write_bytes(b"\xfe\xff" + "batch size".encode("utf-16-be"))
    assert "batch size" in read_paper_text(u16be)


def test_detection_dict_shape() -> None:
    d = MethodClassDetection(
        proposal="stochastic", stochastic_evidence={"epochs": 2}, note="n"
    )
    assert detection_dict(d) == {
        "proposal": "stochastic",
        "evidence": {"deterministic": {}, "stochastic": {"epochs": 2}},
        "note": "n",
    }


# --- CLI ----------------------------------------------------------------------


def test_cli_confident_proposal_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paper = tmp_path / "paper.txt"
    paper.write_text(TRAINING_TEXT, encoding="utf-8")
    rc = main(["detect-method-class", "--paper-txt", str(paper)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["proposal"] == "stochastic"
    assert out["evidence"]["stochastic"]


def test_cli_abstention_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paper = tmp_path / "paper.txt"
    paper.write_text(CLOSED_FORM_TEXT + TRAINING_TEXT, encoding="utf-8")
    rc = main(["detect-method-class", "--paper-txt", str(paper)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert out["proposal"] is None
    assert DECLARE_EXPLICITLY in out["note"]


def test_cli_missing_paper_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit 2, distinct from abstention's exit 1 (red-team P3): a sweep must
    not record 'ambiguous — declare explicitly' for a paper it never read."""
    rc = main(["detect-method-class", "--paper-txt", str(tmp_path / "absent.txt")])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "cannot read paper text" in captured.err


def test_run_path_still_requires_explicit_method_class() -> None:
    """The gate is unchanged: a proposal exists only on stdout; an oracle
    without an explicit method_class still fails closed (and the message now
    points at the helper)."""
    from ara_step2.cli import _method_class

    with pytest.raises(SystemExit, match="detect-method-class"):
        _method_class({})
