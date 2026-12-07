"""Conservative method-class detection over a paper's extracted text (M4).

``detect_method_class`` PROPOSES ``deterministic`` or ``stochastic`` from
vocabulary evidence; it never decides. The run path's fail-closed gate is
unchanged: ``oracle.json`` must declare ``method_class`` explicitly
(``cli._method_class``), and an explicit declaration is never overridden by
this heuristic — the proposal's only consumers are a human editing the oracle
(via ``ara-step2 detect-method-class``) and the ``extract-oracle`` draft
cross-check. Everything here runs HOST-side on trusted input; nothing is
staged.

The decision rule is deliberately one-sided: propose a class only when at
least ``MIN_FAMILIES`` distinct term families (and ``MIN_HITS`` total hits)
support it AND ZERO families support the other class. Anything else —
both vocabularies present, or not enough of either — abstains with
"declare method_class explicitly". Calibration on the two acceptance
fixtures:

* DLinear (arXiv:2205.13504): stochastic families only (neural network,
  deep learning, pre-training), zero closed-form vocabulary -> proposes
  ``stochastic``.
* Linear/OLS (arXiv:2403.14587): saturated with BOTH vocabularies — the
  paper's contribution is that gradient-trained linear models are equivalent
  to closed-form OLS -> genuinely ambiguous -> abstains. A vocabulary count
  cannot tell a paper's PROPOSED method from its baselines (the M3 lesson),
  so a human must declare.

Failure direction: any read/decode weirdness yields fewer matches, which
yields abstention — READ failures can only push toward "ask a human". A
confident proposal, however, is NOT guaranteed correct (Codex, M4 round 1):
a paper whose text is vocabulary-one-sided about methods it does not propose
(e.g. a related-work section rich in training terms inside a closed-form
paper, or a survey) can clear the bar. The proposal is a review aid — the
run path never consumes it, and the extract-oracle promotion review against
the paper itself is the backstop for a detector and extraction model that
are wrong in the same direction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# Each family is one CONCEPT; distinct families are counted, not raw hits, so
# a single repeated phrase cannot dominate the rule. Phrase words are joined
# with ``_WORD_JOIN`` at match time ("closed form" matches "closed-form",
# "closed\nform", "closedform", "closed-\nform" — but never across a
# paragraph break). Inflections are listed explicitly — matches are
# word-bounded, never substrings ("tools" must not hit OLS, "adamant" must
# not hit the optimizer family) — and no phrase may be contained in another
# family's phrase, or one mention would count as two concepts.

_DETERMINISTIC_FAMILIES: dict[str, tuple[str, ...]] = {
    "closed-form": ("closed form",),
    "least-squares": ("least squares",),
    # NO "ordinary least squares" variant here: the least-squares family
    # already fires inside that phrase, and listing it in a second family
    # would let ONE textual mention count as two "distinct" concepts
    # (red-team P2). test_no_cross_family_phrase_containment pins the rule.
    "ols": ("ols",),
    "normal-equations": ("normal equation", "normal equations"),
    "pseudo-inverse": ("pseudo inverse", "pseudoinverse", "moore penrose"),
    "analytical-solution": ("analytical solution", "analytic solution"),
    "matrix-inversion": ("matrix inversion",),
    "training-free": ("training free", "no training", "without training"),
}

_STOCHASTIC_FAMILIES: dict[str, tuple[str, ...]] = {
    "epochs": ("epoch", "epochs"),
    "learning-rate": ("learning rate", "learning rates"),
    "optimizer": ("optimizer", "optimiser", "adam", "adamw", "sgd", "rmsprop"),
    "batch-size": ("batch size", "batch sizes", "minibatch", "mini batch"),
    "gradient-descent": (
        "gradient descent",
        "backpropagation",
        "back propagation",
        "backprop",
    ),
    "dropout": ("dropout",),
    "random-seed": (
        "random seed",
        "random seeds",
        "random initialization",
        "random initialisation",
    ),
    "early-stopping": ("early stopping",),
    "weight-decay": ("weight decay",),
    "neural-network": ("neural network", "neural networks", "deep neural"),
    "deep-learning": ("deep learning",),
    "pretrain-finetune": (
        "pre train",
        "pre trained",
        "pre training",
        "fine tune",
        "fine tuned",
        "fine tuning",
    ),
}

# Propose only on >= MIN_FAMILIES distinct families, >= MIN_HITS total hits,
# and ZERO families on the other side. Three families, not two (Codex
# [medium], M4 round 1): a deterministic paper whose related-work section
# mentions "neural networks ... deep learning" would reach two stochastic
# families with zero deterministic ones — a wrong CONFIDENT proposal, which
# also silently agrees with (instead of cross-checking) an extraction model
# making the same mistake. Both acceptance fixtures clear the higher bar.
MIN_FAMILIES = 3
MIN_HITS = 3

DECLARE_EXPLICITLY = "declare method_class explicitly in oracle.json"


# How phrase words may be joined in extracted PDF text: nothing
# ("closedform"), spaces/NBSP, a hyphen, and/or ONE line break — including
# the hyphenated wrap "closed-\nform". Bounded to a single newline so a
# phrase can never span a paragraph break ("...is closed.\n\nForm follows..."
# must not phantom-hit closed-form; red-team P3), and with no unbounded
# alternation nesting, so matching stays linear on adversarial text.
_WORD_JOIN = r"[ \t\xa0]*-?(?:\r?\n)?[ \t\xa0]*"


def _family_pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    alts = []
    for phrase in phrases:
        words = [re.escape(w) for w in phrase.split()]
        alts.append(_WORD_JOIN.join(words))
    return re.compile(r"\b(?:" + "|".join(alts) + r")\b")


_DETERMINISTIC_RES = {
    name: _family_pattern(p) for name, p in _DETERMINISTIC_FAMILIES.items()
}
_STOCHASTIC_RES = {name: _family_pattern(p) for name, p in _STOCHASTIC_FAMILIES.items()}


@dataclass(frozen=True)
class MethodClassDetection:
    """The heuristic's proposal plus the evidence it rests on.

    ``proposal`` is ``"deterministic"``, ``"stochastic"``, or ``None``
    (abstained). The evidence dicts map family name -> hit count (nonzero
    families only) so a reviewer can audit WHY without rereading the paper.
    """

    proposal: str | None
    deterministic_evidence: dict[str, int] = field(default_factory=dict)
    stochastic_evidence: dict[str, int] = field(default_factory=dict)
    note: str = ""


def read_paper_text(path: Path) -> str:
    """Read extracted paper text robustly (host-side, trusted input).

    Handles the fixtures' known wrinkles — BOM'd UTF-16 and stray NUL bytes —
    without ever raising on content: undecodable bytes are replaced, NULs
    stripped (they would split match tokens). A worst-case bad decode just
    reduces matches, and fewer matches can only produce abstention."""
    data = path.read_bytes()
    if data.startswith(b"\xff\xfe"):
        text = data.decode("utf-16-le", errors="replace")
    elif data.startswith(b"\xfe\xff"):
        text = data.decode("utf-16-be", errors="replace")
    else:
        text = data.decode("utf-8", errors="replace")
    return text.replace("\x00", "")


def _family_hits(text: str, patterns: dict[str, re.Pattern[str]]) -> dict[str, int]:
    hits = {}
    for name, pattern in patterns.items():
        n = len(pattern.findall(text))
        if n:
            hits[name] = n
    return hits


def detect_method_class(text: str) -> MethodClassDetection:
    """Propose a method class from paper text, or abstain (see module note)."""
    lowered = text.lower()
    det = _family_hits(lowered, _DETERMINISTIC_RES)
    sto = _family_hits(lowered, _STOCHASTIC_RES)

    def _confident(evidence: dict[str, int], other: dict[str, int]) -> bool:
        return (
            len(evidence) >= MIN_FAMILIES
            and sum(evidence.values()) >= MIN_HITS
            and not other
        )

    if _confident(det, sto):
        return MethodClassDetection(
            proposal="deterministic",
            deterministic_evidence=det,
            note="closed-form vocabulary only",
        )
    if _confident(sto, det):
        return MethodClassDetection(
            proposal="stochastic",
            stochastic_evidence=sto,
            note="training vocabulary only",
        )
    if det and sto:
        note = f"ambiguous: both vocabularies present — {DECLARE_EXPLICITLY}"
    else:
        note = f"insufficient method vocabulary — {DECLARE_EXPLICITLY}"
    return MethodClassDetection(
        proposal=None,
        deterministic_evidence=det,
        stochastic_evidence=sto,
        note=note,
    )


def detection_dict(d: MethodClassDetection) -> dict[str, object]:
    """The JSON shape the CLI emits and ``extract-oracle`` embeds."""
    return {
        "proposal": d.proposal,
        "evidence": {
            "deterministic": dict(d.deterministic_evidence),
            "stochastic": dict(d.stochastic_evidence),
        },
        "note": d.note,
    }
