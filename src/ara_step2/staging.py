"""Assemble the agent's staged input directory (plan A5i/A6).

The staged dir is the contamination boundary's input surface: it holds ONLY the
paper, the Step-1 scaffold, and code-free data. The oracle, the reference repo,
and anything result-shaped must never land here — guards below enforce the
obvious violations fail-closed (they are a tripwire, not the whole boundary;
the redaction test in M2 adds the no-oracle-values-anywhere assertion).

Staging COPIES the data (no symlinks): the staged dir is later bind-mounted
read-only into the execution container, where a symlink to a host path outside
the mount would dangle.

Per A5i the harness must not pre-select reproduction targets, so staging takes
the paper's full available dataset set and the brief (TASK.md) instructs the
agent to choose the reported cells from the paper itself.

``synth.py`` gives the agent read access to everything under the staged root
(and nothing else); ``TASK.md`` is the task brief + the published A3 record
vocabulary (schema, not values — plan A3's "no spelling lottery").
"""

from __future__ import annotations

import csv
import fnmatch
import functools
import io
import json
import math
import re
import shutil
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .compare import refuse_draft_oracle

PAPER_NAME = "paper.txt"
SCAFFOLD_NAME = "scaffold.py"
PROFILE_NAME = "profile.json"
DATA_DIRNAME = "data"
TASK_NAME = "TASK.md"

# Obvious code carriers: data must be code-free (A5i). Extension-based — a
# tripwire for staging mistakes, not a security scanner.
_CODE_SUFFIXES = {
    ".py",
    ".ipynb",
    ".sh",
    ".bash",
    ".zsh",
    ".r",
    ".jl",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".ts",
    ".go",
    ".rs",
}
# Result-shaped names that must never be staged (oracle/results live host-side).
_FORBIDDEN_STEMS = {"oracle", "results", "assessment"}
# Paper/graph artifacts are never legitimate DATA (Codex [high], rounds 3-4):
# a stray data/paper.txt or data/profile.json would ride into arms that
# withhold those surfaces (B/C), bypassing the per-arm exclusions with the
# same paper-identity leak. Data-dir-only — the same names ARE valid root
# sources. Matched per DOT-SEGMENT of every path component (file or dir), so
# the whole variant family fails closed — profile.json.bak,
# linear.profile.json, a data/profile.json/ DIRECTORY, nested copies — while
# ordinary data names (paper_stocks.csv, profiles.csv) pass.
_DATA_FORBIDDEN_STEMS = _FORBIDDEN_STEMS | {"paper", "profile", "provenance"}


def _forbidden_artifact_component(name: str) -> bool:
    return any(seg in _DATA_FORBIDDEN_STEMS for seg in name.lower().split("."))


# The task brief is assembled per ARM (plan A6): each arm's brief lists only
# the files that arm actually stages (a brief naming an absent file would be
# both confusing and a hint that something was withheld), while the module
# contract — invocation, record schema, vocabulary, compute-from-data — is
# shared verbatim so arms stay comparable.
_BRIEF_HEADER = """\
# Reproduction task

You are given, in this directory:

"""
_BRIEF_INPUT_PAPER = "- `paper.txt` — the paper's full text (extracted from its PDF).\n"
_BRIEF_INPUT_SCAFFOLD = """\
- `scaffold.py` — a stub workflow scaffold generated from the paper (structure
  and provenance quotes only; every function body is an empty stub).
"""
# Arm B withholds the paper, and its brief must be PAPER-FREE throughout
# (Codex [high]): even naming the paper as the scaffold's provenance primes a
# memorizing model to identify it and recall its results table, biasing
# graph_loss toward recall rather than scaffold-only evidence.
_BRIEF_INPUT_SCAFFOLD_ONLY = """\
- `scaffold.py` — a stub workflow scaffold (structure and provenance quotes
  only; every function body is an empty stub).
"""
_BRIEF_INPUT_PROFILE = (
    "- `profile.json` — the extracted workflow-graph profile (when present).\n"
)
# Arm D withholds the paper AND the scaffold; like arm B's brief, D's must be
# paper-free throughout (no provenance mention, no "the paper reports").
_BRIEF_INPUT_PROFILE_ONLY = """\
- `profile.json` — a structured workflow-graph profile: source/process/sink
  nodes with quoted evidence, plus a metadata block with hyperparameters.
"""
_BRIEF_INPUT_DATA = """\
- `data/` — the raw datasets (CSV files). This is ALL the data available.
  There is no network access anywhere in this task.
"""

_BRIEF_GOAL_PAPER = """\

## Goal

Write ONE standalone Python module that reproduces the paper's reported
numeric results from the data by implementing the paper's own methodology.

Implement the method exactly as the paper describes it. If a step, formula,
data split, or assumption in the paper looks wrong, suboptimal, or incomplete,
follow the paper as written rather than substituting a corrected or improved
version. The task is to test whether the paper's own described method
reproduces the paper's own numbers, so a faithful reproduction of a flawed
method is the intended behaviour, not a mistake. (When you validate your work,
check that you implemented the described method faithfully — not that the
method itself is optimal.)
"""
_BRIEF_GOAL_SCAFFOLD_ONLY = """\

## Goal

Write ONE standalone Python module that implements the workflow the scaffold
describes and computes its numeric evaluation results from the data.

Implement the workflow exactly as the scaffold describes it. If a step or
assumption in the scaffold looks wrong, suboptimal, or incomplete, follow it
as written rather than substituting a corrected or improved version. (When you
validate your work, check that you implemented the described workflow
faithfully — not that the workflow itself is optimal.)
"""
_BRIEF_GOAL_PROFILE_ONLY = """\

## Goal

Write ONE standalone Python module that implements the workflow the profile
describes and computes its numeric evaluation results from the data.

Implement the workflow exactly as the profile describes it: its process nodes,
their quoted evidence, and the hyperparameter values in the metadata block. If
a step or assumption in the profile looks wrong, suboptimal, or incomplete,
follow it as written rather than substituting a corrected or improved version.
(When you validate your work, check that you implemented the described
workflow faithfully — not that the workflow itself is optimal.)
"""

_BRIEF_COVER_PAPER = """\
- Cover the results the paper reports for the datasets present in `data/`.
  You choose the cells from the paper itself; do not invent cells the paper
  does not report.
- Report the results of the paper's PROPOSED method — the method the paper
  itself introduces and evaluates — not a baseline it compares against
  (records carry no method field, so a baseline's numbers are not a
  substitute).
"""
_BRIEF_COVER_SCAFFOLD_ONLY = """\
- Cover the result cells the scaffold's structure and provenance quotes
  indicate, for the datasets present in `data/`; do not invent cells nothing
  in the scaffold points to.
"""
_BRIEF_COVER_PROFILE_ONLY = """\
- Cover the result cells the profile's sink nodes and quoted evidence
  indicate, for the datasets present in `data/`; do not invent cells nothing
  in the profile points to.
"""


def _brief_contract_head(metric_source: str, *, task_shape: str = "forecasting") -> str:
    """The shared contract block; ``metric_source`` is the one phrase that
    names where the metric vocabulary comes from ("the paper reports" for arms
    A/C, "the workflow evaluates" for the paper-free arm B).

    ``task_shape`` changes ONLY the record-field vocabulary. The five-field
    JSON schema stays fixed so tabular papers can reuse the existing comparator
    with the convention ``horizon=1`` instead of inventing a second result
    format.
    """
    if task_shape == "forecasting":
        vocabulary = (
            "- Vocabulary: `dataset` = the CSV filename stem exactly as it appears in\n"
            "  `data/` (e.g. `ETTh1`); `metric` = the lowercase short metric name "
            + metric_source
            + """ (e.g. `mse`, `mae`); `horizon` = the prediction length as an integer;
  `scale` = `standardized` when the metric is computed on standardized
  (z-scored) data — the common convention in this literature — else `raw`.
"""
        )
    elif task_shape == "tabular":
        vocabulary_source = (
            "the paper itself"
            if metric_source == "the paper reports"
            else "the workflow evidence"
        )
        vocabulary = (
            "- Vocabulary: `dataset` = the dataset name/stem; `metric` = the "
            "lowercase metric name "
            + metric_source
            + """ (e.g. `accuracy`, `f1`, `rmse`); `horizon` = the fixed integer 1
  (this task has no forecast horizon; always emit 1); `scale` = the evaluation
  protocol/split the metric is computed on, chosen from """
            + vocabulary_source
            + """ (e.g.
  `test`, `test-accuracy`).
"""
        )
    else:
        raise ValueError(
            f"unknown task_shape {task_shape!r} (expected 'forecasting' or 'tabular')"
        )
    return (
        """\

## Module contract (the harness runs your module exactly like this)

    python module.py --out <path>

- Read data ONLY from `./data` (the directory sits next to your module when it
  runs; use a path relative to your module's own file location).
- Write a JSON list of records to the `--out` path. Each record is exactly:

      {"dataset": str, "horizon": int, "metric": str, "scale": str, "value": float}

"""
        + vocabulary
        + """- Emit ONE record per unique (dataset, horizon, metric, scale); at most 64
  records; every value must be a finite number; no extra JSON keys.
"""
    )


_BRIEF_DETERMINISM_DETERMINISTIC = """\
- The module must be deterministic: running it twice on the same data must
  produce the same values (seed anything stochastic).
"""
# Stochastic fixtures (M3): the module must expose its randomness through one
# --seed argument. CONTRACT ONLY (ADR 0005 / Codex [high]): the brief states
# the flag and the per-seed determinism requirement, never that (or how) the
# harness re-runs with different seeds — that is audit mechanism, and
# disclosing it invites seed-indexed tailored outputs instead of the method.
_BRIEF_DETERMINISM_STOCHASTIC = """\
- The module must accept an optional integer `--seed` argument
  (`python module.py --out <path> --seed 0`) and derive ALL stochastic choices
  (weight init, shuffling, dropout, ...) from it: same data + same seed must
  reproduce identical values.
"""
DEFAULT_IMPORTS = ("numpy", "pandas", "scikit-learn")


def _brief_imports_line(imports: tuple[str, ...]) -> str:
    """Fixture-dependent: the execution image installs the fixture's pinned
    lock (torch for a trained method, sklearn for a closed-form one)."""
    return (
        "- Third-party imports available: "
        + ", ".join(imports)
        + " (pinned versions).\n"
        + "  Nothing else is installed and there is no network.\n"
    )


_BRIEF_CONTRACT_TAIL = """\
- The module must COMPUTE its results from `./data` — it must fail if the data
  is absent, and its output must depend on the data's contents.
- Before finalizing, validate your implementation on a held-out split of the
  provided data (e.g. train on an earlier segment, check your metric on a
  later one you did not fit on) and iterate until your own validation looks
  sound. The harness reports only execution errors, never result quality —
  your own validation is the only quality signal you will get.
- Reproduction is scored on whether the values are genuinely computed by the
  method. A module that emits pre-known constants — copied from any text,
  recalled from memory, or guessed — is scored as a FAILED reproduction even
  if its numbers look plausible.
"""

ARMS = ("A", "B", "C", "D", "E")


def task_brief(
    arm: str,
    *,
    stochastic: bool = False,
    task_shape: str = "forecasting",
    imports: tuple[str, ...] = DEFAULT_IMPORTS,
) -> str:
    """The staged ``TASK.md`` text for one arm: A (paper + scaffold +
    profile), B (scaffold-only), C (paper-only), D (profile-only), or
    E (paper + profile). Inputs listed match exactly what the arm stages; the
    module contract is shared verbatim across arms.
    ``stochastic`` (the fixture's method_class) swaps the determinism bullet
    for the ``--seed`` contract (M3 multi-run); ``task_shape`` chooses the
    field vocabulary without changing the record schema; ``imports`` names the
    fixture's installed stack."""
    if arm == "A":
        inputs = _BRIEF_INPUT_PAPER + _BRIEF_INPUT_SCAFFOLD + _BRIEF_INPUT_PROFILE
        goal, cover = _BRIEF_GOAL_PAPER, _BRIEF_COVER_PAPER
        metric_source = "the paper reports"
    elif arm == "B":
        inputs = _BRIEF_INPUT_SCAFFOLD_ONLY
        goal, cover = _BRIEF_GOAL_SCAFFOLD_ONLY, _BRIEF_COVER_SCAFFOLD_ONLY
        metric_source = "the workflow evaluates"
    elif arm == "C":
        inputs = _BRIEF_INPUT_PAPER
        goal, cover = _BRIEF_GOAL_PAPER, _BRIEF_COVER_PAPER
        metric_source = "the paper reports"
    elif arm == "D":
        # Paper-free throughout, like arm B: the brief must not reveal that a
        # paper exists behind the profile (ADR-0010).
        inputs = _BRIEF_INPUT_PROFILE_ONLY
        goal, cover = _BRIEF_GOAL_PROFILE_ONLY, _BRIEF_COVER_PROFILE_ONLY
        metric_source = "the workflow evaluates"
    elif arm == "E":
        inputs = _BRIEF_INPUT_PAPER + _BRIEF_INPUT_PROFILE
        goal, cover = _BRIEF_GOAL_PAPER, _BRIEF_COVER_PAPER
        metric_source = "the paper reports"
    else:
        raise ValueError(f"unknown arm {arm!r} (expected one of {ARMS})")
    if stochastic:
        determinism = _BRIEF_DETERMINISM_STOCHASTIC
    else:
        determinism = _BRIEF_DETERMINISM_DETERMINISTIC
    return (
        _BRIEF_HEADER
        + inputs
        + _BRIEF_INPUT_DATA
        + goal
        + _brief_contract_head(metric_source, task_shape=task_shape)
        + cover
        + _brief_imports_line(imports)
        + determinism
        + _BRIEF_CONTRACT_TAIL
    )


TASK_BRIEF = task_brief("A")


@dataclass(frozen=True)
class StagedInputs:
    root: Path
    paper: Path | None  # absent in arm B (scaffold-only)
    scaffold: Path | None  # absent in arm C (paper-only)
    data_dir: Path
    task: Path
    profile: Path | None


class StagingError(ValueError):
    """A contamination-boundary staging guard fired."""


# --- paper-redacted arm: whole-staged-dir redaction (plan A5ii/A6) -------------
#
# The redacted arm must remove the paper's reported RESULT values from every
# surface the agent can READ them as a stated result. Matching is by PARSED
# VALUE, not string form: a numeric-literal regex finds every number in a file
# and each is compared as a float to the reported values. This is correct by
# construction for every spelling — ``0.376``, ``.376``, ``0.3760``, ``3.76e-1``,
# ``3.76E-01`` all parse to the same float; a DIFFERENT number that merely shares
# digits (``10.3764``, ``-0.376``, ``0.376e-2``, a coarser rounding ``0.38``)
# parses to a different float and is left alone. So redaction removes only the
# actual reported values, never digits of unrelated methodology numbers (which
# would bias ``leak = score(intact) − score(redacted)`` toward lost context).
#
# Two surface classes:
# * TEXT surfaces — paper.txt, the scaffold (its ``# Source quote:`` comments
#   embed the paper's results table), the profile, the task brief, and every
#   non-matrix sidecar wherever it sits (a ``data/README``, ``data/notes.txt``,
#   ``data/metrics.json``). REDACTED in place and hard-scanned; any surviving
#   value FAILS the staging closed.
# * RAW DATA matrices (``.csv``/``.tsv``) — copied VERBATIM (redacting a cell
#   would corrupt the reproduction) and checked for reported values: any that
#   appears fails the staging CLOSED, unless the fixture certified its magnitude
#   AND data-relative path glob in ``allow_data_values`` AND the file is large
#   enough to be bulk raw data (a reported metric can, by chance, equal one raw
#   sensor cell — the real ETT data has a single 0.448 reading — and that
#   unlabelled cell is not "the answer leaking"). No silent tolerance, so a
#   single-cell result table wrongly staged as data cannot slip by. Path NAMES
#   are scanned too (visible via ``list_files``).
#
# The dynamic anti-hardcode check (A5iii) separately guards a module keying off a
# specific data value.

# Every staged file falls in one of three classes (see :func:`_classify`):
#   * "text"   — a readable-result surface: redacted in place + hard-scanned
#     (fail closed on any survivor). The four root surfaces plus prose/markup
#     sidecars, wherever they sit (a data/README, data/notes.txt, data/meta.json).
#   * "matrix" — a TEXT-encoded numeric matrix (.csv/.tsv): copied verbatim and
#     coincidence-checked. A certified raw-cell coincidence is tolerated only
#     when the value's certified data-relative glob matches and the file is
#     bulk-sized; small result-shaped tables fail closed.
#   * "opaque" — a binary / archive / image / array blob (.npy, .parquet, .jpg,
#     .gz, ...): copied VERBATIM, never decoded (decoding would corrupt it) and
#     never scanned (a reported value is not readable from a binary blob as a
#     stated result). Spreadsheet formats are NOT allowed as data at all (M4:
#     they are result-table carriers this scanner cannot see into — fail
#     closed, convert to CSV).
_ROOT_TEXT_NAMES = frozenset({PAPER_NAME, SCAFFOLD_NAME, PROFILE_NAME, TASK_NAME})
_TEXT_MATRIX_SUFFIXES = frozenset({".csv", ".tsv"})
# M4 edge 1: a binary spreadsheet under data/ was classified opaque and never
# scanned — but spreadsheets are exactly how RESULT TABLES travel, and raw
# data in this pipeline is CSV/arrays. Refuse them outright (curation error).
# Matched per DOT-SEGMENT (Codex: results.xlsx.bak, mixed case) like the
# artifact-name guard — the whole variant family fails closed.
_SPREADSHEET_SEGMENTS = frozenset({"xlsx", "xls", "ods", "xlsm", "xlsb"})
# M4 edge 3: a file with a text-shaped NAME is a readable-result surface even
# when its bytes are not clean UTF-8 (Latin-1 accents, stray NULs from an
# extraction) — the agent's read_file shows its ASCII digits regardless, so
# classifying it opaque would skip scanning a surface the agent can read.
# Matched per DOT-SEGMENT after the stem (notes.txt.bak, log.jsonl.old).
_TEXT_NAME_SEGMENTS = frozenset(
    {
        "txt",
        "md",
        "rst",
        "json",
        "jsonl",
        "ndjson",
        "log",
        "yaml",
        "yml",
        "xml",
        "html",
        "htm",
    }
)


def _has_segment(name: str, segments: frozenset[str]) -> bool:
    """True when any dot-segment AFTER the stem matches (``a.txt.bak`` has
    segments ``txt``/``bak``; a file simply NAMED ``txt`` does not match)."""
    return any(seg in segments for seg in name.lower().split(".")[1:])


# Terminal compression/archive suffixes: the BYTES are a container, whatever
# the inner name says — never text-rewritable (Codex M4 round 6).
_ARCHIVE_SUFFIXES = frozenset(
    {".gz", ".bz2", ".xz", ".zst", ".zip", ".tar", ".tgz", ".7z", ".rar", ".lz4"}
)


# A complete numeric literal: optional sign, int/float mantissa, optional
# exponent. The leading ASCII ``(?<![0-9.])`` refuses only a preceding digit or
# dot, so a value glued to a separator/letter (``mse_0.376``, ``MSE-0.376``) is
# still found while a fragment of a LONGER number (``0.376`` inside ``10.3764``
# or a version ``.2`` in ``3.5.2``) is not. Digits embedded in an IDENTIFIER
# (the ``1`` in ``ETTh1``, ``M4``) are excluded afterward by
# :func:`_is_identifier_digit` — only a BARE integer flanked by a
# letter/underscore, so a decimal value after a separator is unaffected.
_NUMERIC_RE = re.compile(
    r"(?<![0-9.])[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][-+]?[0-9]+)?"
)
_NUMERIC_TOKEN_RE = re.compile(
    r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][-+]?[0-9]+)?\Z"
)
# No letter-lookbehind (Codex [high], round 4): 'MSE.0240.373' must yield the
# malformed run '.0240.373' — a lookbehind refusing letter-preceded starts
# skipped the dot and re-matched '0240.373' as one VALID token, hiding the
# '.373' target. Identifier digits ('ETTh1' -> blob '1') are already harmless:
# a single valid token short-circuits to the core scanner's territory.
_GLUED_NUMERIC_BLOB_RE = re.compile(r"[0-9+\-.][0-9eE+\-.]*")
# Fragments are validated with _NUMERIC_TOKEN_RE ITSELF — the exact grammar
# the core tokenizer accepts — never a hand-mirrored subset (Codex [high],
# improvements rounds 2-3: every reduced re-spelling of the grammar left a
# reachable spelling out: '.373', then '373.e+3' and glued '1e31e3'). One
# grammar, two consumers; they cannot diverge again by construction.
# Fragment starts are the characters a numeric token can begin with.
_FRAGMENT_START_CHARS = frozenset("0123456789.+-")
_MAX_GLUED_NUMERIC_BLOB_CHARS = 200
_TOO_LONG_GLUED_FRAGMENT = "<too long to scan safely>"
_IDENT_FLANK = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")


def _is_identifier_digit(text: str, start: int, end: int) -> bool:
    """True when the matched token is a BARE integer that is part of an
    identifier — flanked by a letter or underscore (``ETTh1``, ``M4``, ``h1``) —
    and so must not be treated as a reported value. A token with a decimal point
    or exponent is a genuine number even next to a separator (``mse_0.376``) and
    is never an identifier digit.

    The left flank is checked at the first DIGIT, not the sign (M4 edge 2): in
    ``MSE-5`` the token is ``-5`` and the char before the DIGIT is the hyphen —
    a delimiter, not an identifier flank — so an integral reported value glued
    by a sign still redacts. An UNDERSCORE-glued integer (``acc_5``) remains
    classified as an identifier digit: ``_5`` is indistinguishable from an
    identifier tail (``h_1``), and the decimal form (``acc_0.5``) is the
    handled spelling — documented residual."""
    core_start = start
    while core_start < end and text[core_start] in "+-":
        core_start += 1
    core = text[core_start:end]
    if "." in core or "e" in core or "E" in core:
        return False
    before = text[core_start - 1] if core_start > 0 else ""
    after = text[end] if end < len(text) else ""
    if core_start > start:
        # Signed token: the sign itself separates the digits from any letter
        # (``MSE-5``); only the RIGHT flank can still make it an identifier.
        return after in _IDENT_FLANK
    return before in _IDENT_FLANK or after in _IDENT_FLANK


# Characters that DENOTE a decimal point across locales/renderings (Codex
# [high], rounds 6-7). A focused ALLOWLIST, not "any non-ASCII between digits"
# (improvements round 8, self-review): that broader rule mapped ``±`` (U+00B1)
# in the ubiquitous ``value±std`` results-table notation to ``.``, turning
# ``0.376±0.001`` into the phantom multi-dot blob ``0.376.0.001`` and failing
# closed on essentially every real ML paper. ``±``/``×``/``−`` are arithmetic,
# not decimal separators, and must be preserved so the two tokens stay
# distinct. The ASCII comma is a member but gated by ``decimal_comma`` (in a
# CSV it is the field delimiter — matrix lane opts out).
_DECIMAL_SEPARATORS = frozenset(
    {
        ",",  # ASCII / European decimal comma (gated by decimal_comma)
        "，",  # FULLWIDTH COMMA
        "．",  # FULLWIDTH FULL STOP  (0．376)
        "٫",  # ARABIC DECIMAL SEPARATOR (٠٫٣٧٣)
        # NOT the middle dot '·': it is far more common as a MULTIPLY glyph
        # in scientific notation ('3·73×10' would be miscut), and its decimal
        # use is a near-extinct historic-UK convention — a documented exotic
        # residual. It stays a multiply glyph in the scientific-notation scan.
    }
)


def _decimal_digit_scan_view(text: str, *, decimal_comma: bool = True) -> str:
    """Normalize Unicode numeric SPELLINGS to ASCII for detection-only scans.

    Two passes (Codex [high], improvements rounds 3, 6, 7 and the round-8
    self-review): decimal DIGITS map via their Unicode decimal value; then a
    known DECIMAL-SEPARATOR character (``_DECIMAL_SEPARATORS`` — fullwidth
    ``．``, Arabic ``٫``, the European comma ``,``, middle dot) flanked by
    decimal digits becomes ``.``, so ``０．３７３``, ``٠٫٣٧٣`` and ``0,373``
    all read ``0.373`` here. Non-separator inter-digit symbols (``±``, ``×``,
    ``−``) are LEFT ALONE — mapping them would phantom-glue ``value±std``.
    This view is DETECTION-ONLY (staged bytes are never rewritten from it), so
    a thousands comma whose joined reading happens to equal a target can at
    worst raise a spurious fail-closed StagingError, never leak a value."""
    out: list[str] = []
    changed = False
    for ch in text:
        try:
            digit = unicodedata.decimal(ch)
        except (TypeError, ValueError):
            out.append(ch)
            continue
        normalized = str(digit)
        changed = changed or normalized != ch
        out.append(normalized)
    seps = _DECIMAL_SEPARATORS if decimal_comma else (_DECIMAL_SEPARATORS - {","})
    if not changed and text.isascii() and not any(s in text for s in seps):
        return text
    view = out
    for i in range(1, len(view) - 1):
        if view[i] not in seps:
            continue
        if view[i - 1].isdigit() and view[i + 1].isdigit():
            view[i] = "."
            changed = True
    return "".join(view) if changed else text


@dataclass(frozen=True)
class RedactionManifest:
    """The reported values (and optional literal spans) to scrub from the
    redacted arm.

    ``values`` are the reported numbers as floats; a numeric token in a staged
    file is a target iff its magnitude is a reported magnitude (so every textual
    spelling — and a delimiter-hyphen sign — is caught, and no different-magnitude
    number is). ``spans`` are literal substrings for a result a bare number
    cannot pin down (e.g. a results-table caption); they match literally.
    ``allow_data_values`` are ``(magnitude, relpath_glob)`` pairs a fixture
    DECLARES may legitimately appear as raw-data cells (a coincidental sensor
    reading equal to a metric) in matching data-relative bulk-sized matrices;
    any other reported value found in a data matrix fails the staging closed —
    there is no silent tolerance.
    """

    values: tuple[float, ...]
    spans: tuple[str, ...] = ()
    placeholder: str = "[REDACTED]"
    allow_data_values: tuple[tuple[float, str], ...] = ()


_ScanHitKind = Literal["value", "span"]


@dataclass(frozen=True)
class _ScanHit:
    token: str
    kind: _ScanHitKind


def redaction_manifest_from_oracle(
    oracle: dict,
    *,
    extra_spans: tuple[str, ...] = (),
    allow_data_values: tuple[tuple[float, str], ...] = (),
    allow_zero_cells: bool = False,
) -> RedactionManifest:
    """Derive the redaction manifest from the oracle: every cell's reported
    ``value`` (plus any ``authors_repo_value`` / ``spec_flaw.alternate_value``
    reference number that must also never appear). ``extra_spans`` carries
    fixture-declared literal spans; ``allow_data_values`` the ``(magnitude,
    relpath_glob)`` pairs the fixture certifies as legitimate raw-data
    coincidences.

    NOTE: values are matched at full float precision, so the oracle must store
    each value at the precision the paper reports it (a paper printing FEWER
    digits would not match — use an ``extra_spans`` entry). A reported value of
    exactly 0.0 FAILS CLOSED: matching a bare 0 would erase every unrelated zero,
    but silently dropping it would leave the redacted arm unable to detect a
    leaked ``0``. Handle a zero-valued cell explicitly — cover it with an
    ``extra_spans`` entry and pass ``allow_zero_cells=True``."""
    refuse_draft_oracle(oracle)
    values: set[float] = set()
    cells = oracle.get("cells", {})
    # A malformed cells container must refuse INDEPENDENTLY of extra_spans:
    # with a span supplied, "if isinstance" skipping a non-dict container
    # would silently drop every numeric target (Codex 2026-07-22, finding 4).
    if not isinstance(cells, dict) or not cells:
        raise StagingError(
            "oracle 'cells' must be a nonempty object; a manifest built over "
            "a malformed container would silently omit every numeric target"
        )
    if isinstance(cells, dict):
        for name, cell in cells.items():
            if not isinstance(cell, dict):
                raise StagingError(
                    f"oracle cell {name!r} is not an object; a malformed cell "
                    "would silently contribute no redactable target"
                )
            # The primary `value` is REQUIRED: a cell missing it would silently
            # omit its target from an otherwise-nonempty manifest (Codex plan
            # review 2026-07-22, finding 3). Optional keys treat null as
            # absent, matching the scorer's contract in compare.py.
            if "value" not in cell:
                raise StagingError(
                    f"oracle cell {name!r} has no 'value'; refusing to build "
                    "a manifest that silently misses it"
                )
            candidates = [("value", cell["value"])]
            if cell.get("authors_repo_value") is not None:
                candidates.append(("authors_repo_value", cell["authors_repo_value"]))
            flaw = cell.get("spec_flaw")
            if isinstance(flaw, dict) and flaw.get("alternate_value") is not None:
                candidates.append(
                    ("spec_flaw.alternate_value", flaw["alternate_value"])
                )
            for key, x in candidates:
                if (
                    isinstance(x, bool)
                    or not isinstance(x, (int, float))
                    or not math.isfinite(float(x))
                ):
                    # A string-typed "0.376" would otherwise be skipped and the
                    # redacted arm would stage the paper INTACT while recording
                    # redacted=True — the one fail-open path in this design.
                    raise StagingError(
                        f"oracle cell {name!r} has a non-numeric {key}: {x!r}; "
                        "refusing to build a manifest that silently misses it"
                    )
                if float(x) == 0.0:
                    if not allow_zero_cells:
                        raise StagingError(
                            "oracle cell reports a value of 0.0, which cannot "
                            "be auto-redacted (a bare-0 target erases all "
                            "zeros); add an extra_spans entry covering it and "
                            "pass allow_zero_cells=True"
                        )
                    continue
                values.add(float(x))
    if not values and not extra_spans:
        raise StagingError(
            "oracle contributes no redactable target (no numeric cell values "
            "and no extra_spans); a --redact run would stage everything intact "
            "while recording redacted=True"
        )
    return RedactionManifest(
        values=tuple(sorted(values)),
        spans=tuple(extra_spans),
        allow_data_values=tuple(allow_data_values),
    )


def _target_magnitudes(manifest: RedactionManifest) -> frozenset[float]:
    return frozenset(abs(v) for v in manifest.values)


def _token_is_target(token: str, magnitudes: frozenset[float]) -> bool:
    """A numeric token is a target iff its MAGNITUDE equals a reported value's.

    Comparing magnitudes (not signed values) catches a positive reported value
    even when extracted text glues a delimiter hyphen onto it — ``MSE-0.376``
    tokenizes as ``-0.376``, whose magnitude 0.376 still matches. The cost is
    redacting a genuine opposite-sign literal of the same magnitude, which is
    rare for the non-negative metrics this targets and is the contamination-safe
    direction. (A reported value of exactly 0 matches every zero — pin it with an
    ``extra_spans`` entry instead.)"""
    try:
        return abs(float(token)) in magnitudes
    except ValueError:  # pragma: no cover - regex only yields parseable tokens
        return False


def _multi_dot_target_blobs(
    text: str, magnitudes: frozenset[float]
) -> list[tuple[str, str]]:
    """Return ``(blob, fragment)`` for glued numeric blobs containing a target.

    PDF table extraction can concatenate adjacent numeric cells with no
    separator, e.g. ``0.0240.373`` or ``1e31e3``. The ordinary numeric regex
    intentionally refuses digit/dot-flanked fragments so it does not redact
    ``0.376`` inside ``10.3764``; that same protection makes glued table
    values invisible. A GLUED blob is therefore simply: contains a digit but
    is NOT a single valid numeric token (Codex rounds 2-3: every narrower
    definition — multi-dot, dot+exponent — left a reachable variant out,
    e.g. the dotless double-exponent ``1e31e3``). Such runs are not
    meaningful scalar numbers, so the contamination-safe response is to fail
    closed and make the operator fix extraction instead of guessing which
    substring should be rewritten.

    False positives are accepted: a version string like ``1.2.3`` (or a year
    range like ``2016-2018`` with an integer target) fails only when one of
    its fragments — validated with the SAME token grammar the core scanner
    uses — equals a target magnitude, which is rare and safer than leaving a
    readable result cell in the redacted arm. Prose like ``e.g.`` is ignored
    because it has no digit.
    """
    hits: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _GLUED_NUMERIC_BLOB_RE.finditer(text):
        blob = m.group(0)
        if not any(ch.isdigit() for ch in blob):
            continue
        if _NUMERIC_TOKEN_RE.fullmatch(blob):
            continue  # one well-formed number: the core scanner's territory
        if len(blob) > _MAX_GLUED_NUMERIC_BLOB_CHARS:
            # Operator-fixable extraction artifact; do not spend unbounded time
            # trying to parse a malformed numeric run.
            key = (blob, _TOO_LONG_GLUED_FRAGMENT)
            if key not in seen:
                seen.add(key)
                hits.append(key)
            continue
        for start in range(len(blob)):
            if blob[start] not in _FRAGMENT_START_CHARS:
                continue
            for end in range(start + 1, len(blob) + 1):
                fragment = blob[start:end]
                # The exact core token grammar — never a mirrored subset.
                if not _NUMERIC_TOKEN_RE.fullmatch(fragment):
                    continue
                key = (blob, fragment)
                if key not in seen and _token_is_target(fragment, magnitudes):
                    seen.add(key)
                    hits.append(key)
    return hits


def redact_text(text: str, manifest: RedactionManifest) -> tuple[str, int]:
    """Replace every manifest span and reported value in ``text`` with the
    placeholder. Spans go first (literal substring, longest-first so an
    overlapping shorter span cannot partially mangle a longer one). Then every
    numeric literal is parsed and replaced iff its magnitude is a reported value
    — so an unrelated number sharing digits (``10.3764``, ``0.376e-2``) is left
    intact. Returns ``(redacted, n)`` with ``n`` the replacement count."""
    n = 0
    for s in sorted(manifest.spans, key=len, reverse=True):
        if s and s in text:
            n += text.count(s)
            text = text.replace(s, manifest.placeholder)
    magnitudes = _target_magnitudes(manifest)

    def _repl(m: re.Match[str]) -> str:
        nonlocal n
        if _is_identifier_digit(m.string, m.start(), m.end()):
            return m.group(0)
        if _token_is_target(m.group(0), magnitudes):
            n += 1
            return manifest.placeholder
        return m.group(0)

    text = _NUMERIC_RE.sub(_repl, text)
    return text, n


def _looks_binary(path: Path) -> bool:
    """True for a binary/opaque blob, decided the way the agent would see it:
    the tool dispatcher reads files as UTF-8, so a file that decodes as valid
    UTF-8 is a readable TEXT surface (a non-English ``README.md`` with many
    multibyte chars included), and one that does not (a NUL byte or an invalid
    UTF-8 sequence) is opaque. A multibyte char split at the 8 KB sample boundary
    is not treated as binary."""
    try:
        sample = path.read_bytes()[:8192]
    except OSError:  # pragma: no cover - staged files are readable
        return True  # unreadable -> skip, fail-safe
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        # Tolerate only a truncated final multibyte char (error at the very end).
        return exc.start < len(sample) - 3
    return False


def _classify(rel: Path, path: Path) -> str:
    """Return the surface class of a staged file: ``text`` (redact + hard-scan),
    ``matrix`` (verbatim, coincidence-check), or ``opaque`` (verbatim, skip)."""
    if str(rel) in _ROOT_TEXT_NAMES:
        return "text"  # root surfaces are text regardless of suffix (scaffold.py)
    if rel.suffix.lower() in _TEXT_MATRIX_SUFFIXES:
        return "matrix"
    # A COMPRESSED/ARCHIVED blob is opaque no matter what earlier segments say
    # (Codex round 6): measurements.txt.gz is gz bytes — text-mode redaction
    # would corrupt the container. Opaque still gets the stripped-view ASCII
    # leak check; compressed content is the documented binary residual.
    if rel.suffix.lower() in _ARCHIVE_SUFFIXES:
        return "opaque"
    # M4 edge 3: a text-NAMED sidecar is a readable surface even when its bytes
    # are not clean UTF-8 (Latin-1, stray NULs): the agent's read_file shows
    # its ASCII digits regardless, so it must be scanned, never opaque. Any
    # dot-segment counts (notes.txt.bak, log.jsonl.old).
    if _has_segment(rel.name, _TEXT_NAME_SEGMENTS):
        return "text"
    # Sniff content so an unrecognized-extension TEXT sidecar is still scanned;
    # only a genuinely binary blob is skipped.
    return "opaque" if _looks_binary(path) else "text"


# Superscript digits/signs and the Unicode minus -> ASCII, so a superscript
# exponent ('10⁻¹') and a real minus glyph normalize before the ×10 match.
_SUPERSCRIPT_MAP = str.maketrans(
    {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁻": "-",
        "⁺": "+",
        "−": "-",  # superscript/Unicode minus
    }
)
# EXPLICIT-MULTIPLY form: mantissa (×|x|·|⋅|*) 10 [^] [{] [sign] exp [}].
# Run on a view with Unicode digits/decimal-separators AND superscripts +
# Unicode minus normalized to ASCII, so a comma mantissa ('3,73×10−1') and a
# superscript/brace exponent ('3.73×10⁻¹', '10^{-1}') all reduce here (Codex
# rounds 10-11). Not digit/dot-flanked on the left so a fragment of a bigger
# number is not a mantissa. Multiply glyphs: × (U+00D7), ASCII x/X, middle
# dot, U+22C5, asterisk.
_SCI_MULT_RE = re.compile(
    r"(?<![0-9.])([0-9]+(?:\.[0-9]+)?)\s*[×xX·⋅*]\s*10\s*"
    r"\^?\s*\{?\s*([+-]?[0-9]+)\s*\}?"
)
# BARE implied-mantissa (value = 1×10^exp), detected on the RAW text so a
# SCIENTIFIC minus (caret, brace, superscript, or the U+2212 MINUS SIGN) is
# distinguished from an ASCII-hyphen RANGE ('pages 10-6'). Three unambiguous
# markers: ^ / {…}; a superscript exponent; or a U+2212 minus with digits.
_SCI_BARE_RE = re.compile(
    r"(?<![0-9.])10\s*"
    r"(?:"
    r"\^\s*\{?\s*([+-]?[0-9]+)\s*\}?"  # 10^-6, 10^{-6}
    r"|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"  # 10⁻⁶ superscript
    r"|−\s*([0-9]+)"  # 10−6 (U+2212)
    r")"
)


def _scientific_x10_hits(
    text: str, magnitudes: frozenset[float]
) -> list[tuple[str, str]]:
    """``(matched_text, canonical)`` for every scientific ``mantissa × 10^exp``
    span (and the bare implied-mantissa ``10^exp`` forms) whose value is a
    target. The value is checked by reconstructing the equivalent e-notation
    (``'3.73e-1'``, ``'1e-6'``) and reusing ``_token_is_target`` — identical
    magnitude logic, no float-rounding divergence (Codex rounds 10-11)."""
    if not magnitudes:
        return []
    hits: list[tuple[str, str]] = []
    # Explicit-multiply form on the fully-normalized view.
    view = _decimal_digit_scan_view(text, decimal_comma=True).translate(
        _SUPERSCRIPT_MAP
    )
    for m in _SCI_MULT_RE.finditer(view):
        enote = f"{m.group(1)}e{m.group(2)}"
        if _token_is_target(enote, magnitudes):
            hits.append((m.group(0), enote))
    # Bare implied-mantissa forms on the RAW text (marker disambiguation).
    for m in _SCI_BARE_RE.finditer(text):
        caret, superscript, minus = m.group(1), m.group(2), m.group(3)
        if caret is not None:
            exp = caret
        elif superscript is not None:
            exp = superscript.translate(_SUPERSCRIPT_MAP)
        else:
            exp = f"-{minus}"
        enote = f"1e{exp}"
        if _token_is_target(enote, magnitudes):
            hits.append((m.group(0), enote))
    return hits


def _scan_text_hits(
    txt: str, manifest: RedactionManifest, *, decimal_comma: bool = True
) -> list[_ScanHit]:
    """Every reported-value token (by magnitude) and literal span present in
    ``txt`` (each kind deduped, order-stable). ``decimal_comma=False`` is the
    CSV lane (Codex round 7 fallout): in a comma-delimited file the comma is a
    FIELD DELIMITER, and mapping it would join adjacent cells (date,value)
    into phantom glued blobs on every row."""
    magnitudes = _target_magnitudes(manifest)
    hits: list[_ScanHit] = []
    seen: set[tuple[_ScanHitKind, str]] = set()

    def _add(token: str, kind: _ScanHitKind) -> None:
        key = (kind, token)
        if key not in seen:
            seen.add(key)
            hits.append(_ScanHit(token=token, kind=kind))

    # NUMERIC detection runs on the normalized view (Unicode digits/
    # separators -> ASCII). LITERAL spans are matched against the RAW text
    # (Codex [medium], round 8: normalization would turn a span like '0,0'
    # into '0.0' and miss the exact bytes the agent still sees) — spans are
    # the documented exact-match escape hatch, e.g. for zero-valued cells.
    view = _decimal_digit_scan_view(txt, decimal_comma=decimal_comma)
    for blob, fragment in _multi_dot_target_blobs(view, magnitudes):
        if fragment == _TOO_LONG_GLUED_FRAGMENT:
            hit = (
                f"multi-dot numeric blob {blob!r} is too long to scan safely "
                f"({len(blob)} chars)"
            )
        else:
            hit = (
                f"multi-dot numeric blob {blob!r} contains target fragment {fragment!r}"
            )
        # This is a fail-closed detector, not an attributable numeric cell
        # spelling, so do not let data-value allowances waive it.
        _add(hit, "span")
    for m in _NUMERIC_RE.finditer(view):
        tok = m.group(0)
        if _is_identifier_digit(view, m.start(), m.end()):
            continue
        if _token_is_target(tok, magnitudes):
            _add(tok, "value")
    # Scientific 'mantissa × 10^exponent' notation (Codex [high], round 10):
    # a real PDF typography (the committed FreqLite text has '1.2 × 10−6') an
    # LLM reads as the value, but which the per-token scanner sees as separate
    # non-target tokens. Detection-only + fail-closed (the redactor cannot
    # rewrite a multi-token ×10 form coherently, same as glued blobs).
    for whole, canonical in _scientific_x10_hits(txt, magnitudes):
        hit = f"scientific notation {whole!r} = target {canonical}"
        _add(hit, "span")
    for s in manifest.spans:
        if s and s in txt:  # raw text, not the normalized view
            _add(s, "span")
    return hits


def _scan_text(
    txt: str, manifest: RedactionManifest, *, decimal_comma: bool = True
) -> list[str]:
    return [
        hit.token for hit in _scan_text_hits(txt, manifest, decimal_comma=decimal_comma)
    ]


def _read_text_surface(path: Path) -> tuple[str, str]:
    """Decode a text surface into a NORMALIZED scan view, PRESERVING
    re-encodability (M4 edge 3 + Codex UTF-16 finding).

    Order matters: UTF-16 must be handled BEFORE the UTF-8 attempt, because
    UTF-16 ASCII text is byte-wise VALID UTF-8 (NUL is a legal UTF-8 code
    point) — decoded that way, ``0.376`` appears as ``0\\x00.\\x003...`` and
    evades the numeric scan while looking scanned. Detection: a BOM, or a
    dominant-NUL byte pattern on one lane of the byte stream (endianness
    heuristic). An undecodable or ambiguous high-NUL surface FAILS CLOSED —
    a surface we cannot normalize must not be handed to the agent as if it
    were scanned. UTF-8 else Latin-1 (total) otherwise; every branch returns
    an encoding whose re-encode round-trips the redacted text."""
    data = path.read_bytes()
    try:
        if data[:2] == b"\xff\xfe" and data[:4] != b"\xff\xfe\x00\x00":
            return data.decode("utf-16-le"), "utf-16-le"
        if data[:2] == b"\xfe\xff":
            return data.decode("utf-16-be"), "utf-16-be"
    except UnicodeDecodeError as exc:
        raise StagingError(
            f"text-named surface cannot be normalized for scanning: {path}"
        ) from exc
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _scan_file_hits(
    path: Path, manifest: RedactionManifest, *, decimal_comma: bool = True
) -> list[_ScanHit]:
    """Reported-value tokens + literal spans present in one file's contents.

    Two views are scanned (Codex rounds 2-3): the PRIMARY decode (what
    redaction rewrites in) and — when the bytes carry NULs — a NUL-STRIPPED
    Latin-1 view. The stripped view is the backstop that closes the whole
    interleave family by construction: an ASCII value encoded as BOM-less
    UTF-16/UTF-32 (or any NUL padding) reads as ``0\\x00.\\x003...`` in every
    per-byte decode, invisible to the numeric regex, yet trivially readable
    to the agent — after stripping NULs it is a plain token again. A value
    visible ONLY in the stripped view cannot be rewritten coherently, so the
    caller's leak guard fails the staging closed on it (heuristic lane
    detection, by contrast, could be steered wrong — Codex round 3)."""
    try:
        data = path.read_bytes()
        txt, _ = _read_text_surface(path)
    except OSError:  # pragma: no cover - staged files are readable
        return []
    hits = _scan_text_hits(txt, manifest, decimal_comma=decimal_comma)
    if b"\x00" in data:
        stripped = data.replace(b"\x00", b"").decode("latin-1")
        seen = {(hit.kind, hit.token) for hit in hits}
        hits.extend(
            h
            for h in _scan_text_hits(stripped, manifest, decimal_comma=decimal_comma)
            if (h.kind, h.token) not in seen
        )
    return hits


def _scan_file(
    path: Path, manifest: RedactionManifest, *, decimal_comma: bool = True
) -> list[str]:
    return [
        hit.token
        for hit in _scan_file_hits(path, manifest, decimal_comma=decimal_comma)
    ]


def find_leaks(staged_root: Path, manifest: RedactionManifest) -> list[tuple[str, str]]:
    """Scan the TEXT surfaces (root files + every non-matrix sidecar) AND every
    staged PATH NAME for a surviving reported value. The agent sees relative
    paths via ``list_files`` before reading anything, so a value/span in a file
    or directory name (``data/0.376.csv``) is a leak too. Returns
    ``(relpath, leaked)`` pairs — empty means the redacted arm is clean. Raw data
    CONTENTS are checked separately by :func:`find_data_coincidences`.

    OPAQUE-classified files get the NUL-stripped ASCII check too (Codex M4
    round 4): a no-extension sidecar (``data/DESCRIPTION``) whose bytes are
    Latin-1 or NUL-interleaved sniffs as binary and would otherwise skip every
    scan, while the agent's replacement-decoding ``read_file`` still shows its
    ASCII value. A stated ASCII value inside ANY blob is result-shaped — fail
    closed. (Non-ASCII-representable encodings inside genuinely binary
    containers remain the documented residual of a byte scanner.)"""
    hits: list[tuple[str, str]] = []
    for p in sorted(staged_root.rglob("*")):
        rel = p.relative_to(staged_root)
        # Path name is visible to the agent regardless of the file's class.
        hits.extend((str(rel), h) for h in _scan_text(str(rel), manifest))
        if not p.is_file():
            continue
        cls = _classify(rel, p)
        if cls == "text":
            hits.extend((str(rel), h) for h in _scan_file(p, manifest))
        elif cls == "opaque":
            hits.extend((str(rel), h) for h in _scan_opaque_stripped(p, manifest))
    return hits


# Bounded streaming for the opaque-blob scan (Codex M4 round 5): legitimate
# raw binaries (.npy/.parquet) can be large; loading them whole would make
# redacted staging fragile. Chunks are NUL-stripped and scanned with an
# overlap carry so a token straddling a boundary is still seen whole; a
# truncated-at-window-end token can at worst FALSE-HIT (fail-closed direction).
_OPAQUE_SCAN_CHUNK = 4 * 1024 * 1024
_OPAQUE_SCAN_OVERLAP = 4096


def _scan_opaque_stripped(path: Path, manifest: RedactionManifest) -> list[str]:
    """Stream the NUL-stripped ASCII leak check over an opaque blob with
    bounded memory."""
    hits: list[str] = []
    seen: set[str] = set()
    carry = b""
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(_OPAQUE_SCAN_CHUNK)
                if not chunk:
                    break
                buf = carry + chunk.replace(b"\x00", b"")
                for h in _scan_text(buf.decode("latin-1"), manifest):
                    if h not in seen:
                        seen.add(h)
                        hits.append(h)
                carry = buf[-_OPAQUE_SCAN_OVERLAP:]
    except OSError:  # pragma: no cover - staged files are readable
        return hits
    return hits


# Field delimiters a raw data matrix might use. The per-cell decimal-comma pass
# tries EVERY one that occurs in the file (see _scan_matrix pass 2).
_MATRIX_DELIMITERS = ",;\t|"

# Certified data-value allowances are for scoped bulk raw matrices, not small
# result tables. A certified value must match both a data-relative relpath glob
# and this size gate. The accepted residual is now an explicit operator choice:
# certifying an over-broad glob (e.g. ``*.csv``) or padding a result table past
# this threshold. Both are operator-side risks; this guard's threat model is
# accident, not a malicious operator.
_ALLOW_BULK_MIN_NUMERIC_CELLS = 512


def _numeric_cell_count(
    cells: list[str], limit: int = _ALLOW_BULK_MIN_NUMERIC_CELLS
) -> int:
    """Count numeric cells, saturating at ``limit``: the bulk gate only needs
    "reached the threshold", and real matrices hold millions of cells — an
    unbounded per-cell scan would add minutes to staging a pixel matrix."""
    count = 0
    for cell in cells:
        view = _decimal_digit_scan_view(cell.strip(), decimal_comma=True)
        if _NUMERIC_TOKEN_RE.fullmatch(view):
            count += 1
            if count >= limit:
                return count
    return count


def _scan_matrix(path: Path, manifest: RedactionManifest) -> tuple[list[_ScanHit], int]:
    """Scan a CSV/TSV matrix for reported-value tokens and numeric cell count.

    TWO passes (Codex [high], rounds 8-12 — the whole-file ``decimal_comma``
    toggle was the wrong abstraction, because a comma can be BOTH the field
    delimiter AND an in-cell decimal separator, e.g. a quoted European export
    ``"0,373","0,410"``):

    1. Whole-file scan with ``decimal_comma=False`` (+ the NUL backstop via
       ``_scan_file``): catches unquoted decimals and every non-comma
       spelling in one fast pass; structural delimiter commas are correctly
       ignored so adjacent columns never phantom-join.
    2. Per-PARSED-CELL scan with ``decimal_comma=True`` for cells that CONTAIN a
       comma — a European-decimal spelling ('52,11' == 52.11), including result
       cells with uncertainty or grouping ('52,11 ± 0,82', '1,234,567.89') that
       pass 1 cannot see. The field delimiter is unknown, can be ambiguous, and
       can vary by block, and csv.Sniffer can pick the WRONG one (Codex
       [critical] x4), so this pass does NOT trust a single delimiter or a
       sampled prefix: it parses the WHOLE file under EVERY delimiter that occurs
       in it and scans each comma-bearing cell, up to
       ``_MAX_GLUED_NUMERIC_BLOB_CHARS``. That length bound is the phantom guard,
       and it is principled rather than heuristic: it is the EXACT threshold above
       which ``_multi_dot_target_blobs`` already calls a numeric run "too long to
       scan safely", so a cell no longer than it CANNOT produce that blob. A wide
       comma matrix mis-parsed under the WRONG delimiter yields a mega-cell far
       longer than the bound (the whole row) and is skipped — it cannot
       phantom-fail — while its real values are still caught by pass 1 and by the
       correct-delimiter parse (where the row splits into short comma-free cells).
       A single-column lone decimal-comma line ('0,373', two fields under ',') is
       caught by the _LONE_DECIMAL_COMMA_RE scan below."""
    hits: list[_ScanHit] = []
    seen: set[tuple[_ScanHitKind, str]] = set()
    numeric_counts: list[int] = []

    def _add(new: list[_ScanHit]) -> None:
        for h in new:
            key = (h.kind, h.token)
            if key not in seen:
                seen.add(key)
                hits.append(h)

    _add(_scan_file_hits(path, manifest, decimal_comma=False))
    try:
        txt, _ = _read_text_surface(path)
    except OSError:  # pragma: no cover - staged files are readable
        return hits, 0
    for delim in _MATRIX_DELIMITERS:
        if delim not in txt:
            continue
        numeric_count = 0
        for row in csv.reader(io.StringIO(txt), delimiter=delim):
            if numeric_count < _ALLOW_BULK_MIN_NUMERIC_CELLS:
                numeric_count += _numeric_cell_count(row)
            for cell in row:
                if "," in cell and len(cell) <= _MAX_GLUED_NUMERIC_BLOB_CHARS:
                    _add(_scan_text_hits(cell, manifest, decimal_comma=True))
        numeric_counts.append(numeric_count)
    numeric_counts.append(_numeric_cell_count(txt.splitlines()))
    # Documented exotic residuals (same family as the ~16-round numeric-spelling
    # residuals; owner-accepted 2026-07-04 — land the solid core, none arise in a
    # real numeric-matrix fixture). The comma-as-decimal-vs-field-delimiter
    # ambiguity has no closed form, so a few crafted-data spellings still escape
    # pass 2 and rely on pass 1 / the operator not staging a result table as data:
    #  1. A comma-THOUSANDS grouped scalar ('1,234,567.89' == 1234567.89) is read
    #     as decimal commas, not reconstructed. ARA's reported values are
    #     accuracies (0-100) and small MSEs, so a grouped-thousands oracle cannot
    #     arise.
    #  2. A SINGLE-COLUMN line that is a decimal-comma value WITH extra text
    #     ('52,11 ± 0,82') is split by the ',' parse into comma-free cells and is
    #     not the exact _LONE_DECIMAL_COMMA_RE token, so it escapes. Multi-column
    #     files (every real fixture) expose it under the non-comma delimiter.
    #  3. The length gate is on whole-cell length, not comma-normalized
    #     numeric-run length, so a > _MAX_GLUED_NUMERIC_BLOB_CHARS PROSE cell that
    #     merely contains a short '52,11' token is skipped even though it could be
    #     scanned safely. Data matrices hold short cells; long prose is a text
    #     sidecar scanned by find_leaks instead.
    # Ambiguity guard (Codex [high], round 15): a headerless line that is a
    # LONE decimal-comma token ('0,373') is split into '0'/'373' by the ','
    # parse above, so scan each such physical line as one value.
    for line in txt.splitlines():
        if _LONE_DECIMAL_COMMA_RE.match(line.strip()):
            _add(_scan_text_hits(line.strip(), manifest, decimal_comma=True))
    return hits, max(numeric_counts, default=0)


_LONE_DECIMAL_COMMA_RE = re.compile(r"\A[+-]?[0-9]+,[0-9]+\Z")


def find_data_coincidences(
    staged_root: Path, manifest: RedactionManifest
) -> list[tuple[str, str, _ScanHitKind, int]]:
    """Reported-value tokens in the TEXT-encoded RAW DATA matrices (``.csv`` /
    ``.tsv``) under ``data/``. Returns
    ``(relpath, token, kind, numeric_cell_count)`` so the caller can suppress an
    operator-certified raw-data coincidence only when the value/path pair is a
    value hit, certified, and the containing file is bulk-sized. Every
    non-certified value, every certified value outside its glob, every literal
    span, and every certified value in a non-bulk matrix fails closed. Opaque
    binary blobs are never scanned (see :func:`_classify`)."""
    hits: list[tuple[str, str, _ScanHitKind, int]] = []
    data_root = staged_root / DATA_DIRNAME
    if not data_root.is_dir():
        return hits
    for p in sorted(data_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(staged_root)
        if _classify(rel, p) != "matrix":
            continue  # text sidecars -> find_leaks; opaque blobs -> skipped
        matrix_hits, numeric_cells = _scan_matrix(p, manifest)
        hits.extend(
            (rel.as_posix(), h.token, h.kind, numeric_cells) for h in matrix_hits
        )
    return hits


# Structure keys that identify a graph2code PaperProfile regardless of the
# file's NAME: the name-based artifact guard is dodged by a rename
# (profile.json -> context.json), and identity strings are not redaction
# targets, so a renamed raw profile under data/ would carry title/authors/
# repository_links into every arm (Codex code review 2026-07-22, finding 1).
_PROFILE_SHAPE_KEYS = frozenset({"nodes_source", "nodes_process", "nodes_sink"})
_PROFILE_SNIFF_BYTES = 8 << 20


def _looks_like_profile_json(p: Path) -> bool:
    try:
        with p.open("rb") as f:
            head = f.read(_PROFILE_SNIFF_BYTES)
    except OSError:
        return False
    if not head.lstrip().startswith(b"{"):
        return False
    # Byte-substring detection, NOT a parse: a profile-shaped file larger
    # than the sniff window would fail json.loads on the truncated head and
    # pass fail-OPEN (Codex recheck 2026-07-22). The sentinel keys are
    # specific enough that a raw-bytes hit in a JSON object head is decisive.
    if any(b'"' + key.encode() + b'"' in head for key in _PROFILE_SHAPE_KEYS):
        return True
    return b'"pdf_path"' in head and b'"title"' in head


def _guard_data_dir(data_dir: Path) -> None:
    if not data_dir.is_dir():
        raise StagingError(f"data dir does not exist: {data_dir}")
    for p in sorted(data_dir.rglob("*")):
        if p.is_symlink():
            raise StagingError(f"data must not contain symlinks: {p}")
        # Directories too: a data/profile.json/ DIR would carry its contents in.
        if _forbidden_artifact_component(p.name):
            raise StagingError(
                f"result/paper/graph artifact must not be staged as data: {p}"
            )
        if p.is_file() and p.suffix.lower() in _CODE_SUFFIXES:
            raise StagingError(f"data must be code-free, found: {p}")
        if p.is_file() and _looks_like_profile_json(p):
            raise StagingError(
                f"profile-shaped JSON must not be staged as data "
                f"(paper-identity carrier regardless of filename): {p}"
            )
        # M4 edge 1: spreadsheets are result-table carriers the leak scanner
        # cannot see into (binary), and raw data here is CSV/arrays — refuse
        # the whole variant family (any dot-segment: results.xlsx.bak too).
        if p.is_file() and _has_segment(p.name, _SPREADSHEET_SEGMENTS):
            raise StagingError(
                f"spreadsheets cannot be staged as data (unscannable "
                f"result-table carrier) — convert to CSV: {p}"
            )


def _guard_source(path: Path, label: str) -> None:
    if not path.is_file():
        raise StagingError(f"{label} does not exist: {path}")
    if path.stem.lower() in _FORBIDDEN_STEMS:
        raise StagingError(f"result-shaped file must not be staged: {path}")


def stage_arm_a(
    *,
    paper_txt: Path,
    scaffold: Path,
    data_dir: Path,
    dest: Path,
    profile: Path | None = None,
    redact: RedactionManifest | None = None,
    stochastic: bool = False,
    task_shape: str = "forecasting",
    imports: tuple[str, ...] = DEFAULT_IMPORTS,
) -> StagedInputs:
    """Assemble the arm-A (paper + scaffold) staged dir at ``dest``.

    ``dest`` must not already contain files (a fresh boundary per run — stale
    content from an earlier run must not leak in). When ``redact`` is given, this
    is the paper-REDACTED variant: every text/code surface is scrubbed of the
    manifest's result values/spans and a fail-closed guard verifies no leak
    survives before the dir is handed to the agent (plan A5ii). The raw data is
    always copied verbatim.
    """
    return _stage(
        arm="A",
        paper_txt=paper_txt,
        scaffold=scaffold,
        profile=profile,
        data_dir=data_dir,
        dest=dest,
        redact=redact,
        stochastic=stochastic,
        task_shape=task_shape,
        imports=imports,
    )


def stage_arm_b(
    *,
    scaffold: Path,
    data_dir: Path,
    dest: Path,
    redact: RedactionManifest | None = None,
    stochastic: bool = False,
    task_shape: str = "forecasting",
    imports: tuple[str, ...] = DEFAULT_IMPORTS,
) -> StagedInputs:
    """Assemble the arm-B (scaffold-only: NO paper and NO profile) staged dir
    at ``dest``.

    ``graph_loss = score(A) − score(B)`` measures what removing the paper text
    costs when the workflow-graph scaffold remains. The brief never mentions
    the absent surfaces. The profile is excluded too (Codex [high]): real
    profiles carry the paper's title, pdf_path, and source quotes — a
    paper-identity beacon that would invite recall-from-memory and corrupt
    ``graph_loss``. Redaction still applies: the scaffold's provenance quotes
    (and any data sidecar) can carry reported values.
    """
    return _stage(
        arm="B",
        paper_txt=None,
        scaffold=scaffold,
        profile=None,
        data_dir=data_dir,
        dest=dest,
        redact=redact,
        stochastic=stochastic,
        task_shape=task_shape,
        imports=imports,
    )


def stage_arm_c(
    *,
    paper_txt: Path,
    data_dir: Path,
    dest: Path,
    redact: RedactionManifest | None = None,
    stochastic: bool = False,
    task_shape: str = "forecasting",
    imports: tuple[str, ...] = DEFAULT_IMPORTS,
) -> StagedInputs:
    """Assemble the arm-C (paper-only, NO scaffold/profile) staged dir at
    ``dest``.

    ``scaffold_value = score(A) − score(C)`` measures what the Step-1 scaffold
    adds over the paper alone. The brief never mentions the absent scaffold;
    the A3 record schema is still published (no spelling lottery, plan A3).
    """
    return _stage(
        arm="C",
        paper_txt=paper_txt,
        scaffold=None,
        profile=None,
        data_dir=data_dir,
        dest=dest,
        redact=redact,
        stochastic=stochastic,
        task_shape=task_shape,
        imports=imports,
    )


# The four identity keys arm D/E cut from the staged profile (ADR-0010): they
# name the paper (title, authors, its PDF, the authors' own repositories) and
# so enable implementation recall, the one contamination channel no
# output-side test catches. Everything else stages unchanged.
_PROJECTION_CUT_KEYS = ("title", "authors", "pdf_path", "repository_links")


def project_profile(profile: dict) -> dict:
    """A deep copy of ``profile`` with exactly the four metadata identity keys
    removed. REFUSES a profile where any of the four is absent: a schema
    change upstream must surface here, not silently stage un-projected
    identity under a different key."""
    if not isinstance(profile.get("metadata"), dict):
        raise StagingError("profile has no metadata object; cannot project")
    projected: dict = json.loads(json.dumps(profile))
    metadata = projected["metadata"]
    missing = [k for k in _PROJECTION_CUT_KEYS if k not in metadata]
    if missing:
        raise StagingError(
            f"profile metadata is missing projection key(s) {missing}; "
            "refusing to project a profile whose identity surface moved"
        )
    for key in _PROJECTION_CUT_KEYS:
        del metadata[key]
    return projected


def _write_projected_profile(profile: Path, work_dir: Path) -> Path:
    """Parse, project, and serialize the profile into ``work_dir`` (which must
    lie OUTSIDE the staging dest so the raw profile never enters it)."""
    try:
        raw = json.loads(profile.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StagingError(f"profile is not readable JSON: {profile}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StagingError(f"profile is not a JSON object: {profile}")
    projected = project_profile(raw)
    out = work_dir / f"projected-{profile.name}"
    out.write_text(
        json.dumps(projected, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return out


def stage_arm_d(
    *,
    profile: Path,
    data_dir: Path,
    dest: Path,
    redact: RedactionManifest | None = None,
    stochastic: bool = False,
    task_shape: str = "forecasting",
    imports: tuple[str, ...] = DEFAULT_IMPORTS,
) -> StagedInputs:
    """Assemble the arm-D (profile-only: NO paper and NO scaffold) staged dir
    at ``dest``.

    The staged ``profile.json`` is the PROJECTED profile (ADR-0010): the four
    metadata identity keys are cut, everything else is unchanged. The raw
    profile file is never copied into ``dest``. Redaction still applies on
    top: the profile is a first-class text surface (``_ROOT_TEXT_NAMES``), so
    a redacted D scrubs oracle values from the projected profile and
    ``find_leaks`` gates the result fail-closed.
    """
    _guard_source(profile, "profile")
    with tempfile.TemporaryDirectory(prefix="arm-d-projection-") as tmp:
        projected = _write_projected_profile(profile, Path(tmp))
        return _stage(
            arm="D",
            paper_txt=None,
            scaffold=None,
            profile=projected,
            data_dir=data_dir,
            dest=dest,
            redact=redact,
            stochastic=stochastic,
            task_shape=task_shape,
            imports=imports,
        )


def stage_arm_e(
    *,
    paper_txt: Path,
    profile: Path,
    data_dir: Path,
    dest: Path,
    redact: RedactionManifest | None = None,
    stochastic: bool = False,
    task_shape: str = "forecasting",
    imports: tuple[str, ...] = DEFAULT_IMPORTS,
) -> StagedInputs:
    """Assemble the arm-E (paper + profile, NO scaffold) staged dir at
    ``dest``.

    E stages the SAME projected profile as arm D so that D-vs-E differs only
    by the paper and E-vs-C differs only by the graph (ADR-0010). The
    projection does not de-identify E: the staged paper itself carries the
    title/authors (and, on some fixtures, the authors' repo URL in-text); it
    exists for contrast hygiene, not contamination control.
    """
    _guard_source(profile, "profile")
    with tempfile.TemporaryDirectory(prefix="arm-e-projection-") as tmp:
        projected = _write_projected_profile(profile, Path(tmp))
        return _stage(
            arm="E",
            paper_txt=paper_txt,
            scaffold=None,
            profile=projected,
            data_dir=data_dir,
            dest=dest,
            redact=redact,
            stochastic=stochastic,
            task_shape=task_shape,
            imports=imports,
        )


def _stage(
    *,
    arm: str,
    paper_txt: Path | None,
    scaffold: Path | None,
    profile: Path | None,
    data_dir: Path,
    dest: Path,
    redact: RedactionManifest | None,
    stochastic: bool = False,
    task_shape: str = "forecasting",
    imports: tuple[str, ...] = DEFAULT_IMPORTS,
) -> StagedInputs:
    """Shared staging engine: guards, verbatim copies, the arm's brief, then
    (for a redacted variant) whole-dir redaction with the fail-closed guard."""
    if paper_txt is not None:
        _guard_source(paper_txt, "paper text")
    if scaffold is not None:
        _guard_source(scaffold, "scaffold")
    if profile is not None:
        _guard_source(profile, "profile")
    _guard_data_dir(data_dir)

    if dest.exists() and any(dest.iterdir()):
        raise StagingError(f"staging dest is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    staged_paper: Path | None = None
    if paper_txt is not None:
        staged_paper = dest / PAPER_NAME
        shutil.copy2(paper_txt, staged_paper)
    staged_scaffold: Path | None = None
    if scaffold is not None:
        staged_scaffold = dest / SCAFFOLD_NAME
        shutil.copy2(scaffold, staged_scaffold)
    staged_profile: Path | None = None
    if profile is not None:
        staged_profile = dest / PROFILE_NAME
        shutil.copy2(profile, staged_profile)
    staged_data = dest / DATA_DIRNAME
    shutil.copytree(data_dir, staged_data, symlinks=False)
    task = dest / TASK_NAME
    task.write_text(
        task_brief(arm, stochastic=stochastic, task_shape=task_shape, imports=imports),
        encoding="utf-8",
    )

    if redact is not None:
        _apply_redaction(dest, redact)

    return StagedInputs(
        root=dest,
        paper=staged_paper,
        scaffold=staged_scaffold,
        data_dir=staged_data,
        task=task,
        profile=staged_profile,
    )


def _data_relative_hit_path(relpath: str) -> str:
    prefix = DATA_DIRNAME + "/"
    return relpath[len(prefix) :] if relpath.startswith(prefix) else relpath


def _segment_glob_matches(pattern_segment: str, path_segment: str) -> bool:
    return re.match(fnmatch.translate(pattern_segment), path_segment) is not None


def _segment_aware_glob_match(pattern: str, data_relpath: str) -> bool:
    # Collapse consecutive '**' segments ('**/**' means '**') and memoize the
    # (pattern_index, path_index) states: without both, stacked '**' segments in
    # a NON-matching allowance backtrack exponentially and can stall staging for
    # minutes instead of failing closed promptly (Codex round-4 [high]).
    pattern_segments: list[str] = []
    for segment in pattern.split("/"):
        if segment == "**" and pattern_segments and pattern_segments[-1] == "**":
            continue
        pattern_segments.append(segment)
    path_segments = data_relpath.split("/")

    @functools.cache
    def _match(pattern_index: int, path_index: int) -> bool:
        if pattern_index == len(pattern_segments):
            return path_index == len(path_segments)
        pattern_segment = pattern_segments[pattern_index]
        if pattern_segment == "**":
            return any(
                _match(pattern_index + 1, next_path_index)
                for next_path_index in range(path_index, len(path_segments) + 1)
            )
        if path_index == len(path_segments):
            return False
        if not _segment_glob_matches(pattern_segment, path_segments[path_index]):
            return False
        return _match(pattern_index + 1, path_index + 1)

    return _match(0, 0)


def _matching_allowance_globs(
    manifest: RedactionManifest, magnitude: float, data_relpath: str
) -> list[str]:
    globs = [
        glob
        for allowed, glob in manifest.allow_data_values
        if abs(allowed) == magnitude
    ]
    return [glob for glob in globs if _segment_aware_glob_match(glob, data_relpath)]


def _certified_allowance_globs(
    manifest: RedactionManifest, magnitude: float
) -> list[str]:
    return [
        glob
        for allowed, glob in manifest.allow_data_values
        if abs(allowed) == magnitude
    ]


def _apply_redaction(staged_root: Path, manifest: RedactionManifest) -> None:
    """Scrub every TEXT surface in place, then fail closed on any surviving leak
    (plan A5ii) — including a value/span in a staged path NAME. Raw data matrices
    are left verbatim but any reported value appearing in one fails closed UNLESS
    the fixture declared its magnitude and data-relative relpath glob in
    ``allow_data_values`` (a certified coincidental sensor reading) and the file
    is bulk-sized raw data; a literal span in a data file always fails closed.
    There is no silent tolerance.
    Redacted arm only."""
    for p in sorted(staged_root.rglob("*")):
        if not p.is_file() or _classify(p.relative_to(staged_root), p) != "text":
            continue  # matrix + opaque files stay verbatim
        original, encoding = _read_text_surface(p)
        glued = _multi_dot_target_blobs(original, _target_magnitudes(manifest))
        if glued:
            if any(fragment == _TOO_LONG_GLUED_FRAGMENT for _, fragment in glued):
                blobs = sorted({blob for blob, _ in glued})
                raise StagingError(
                    "redacted staging cannot safely redact multi-dot numeric "
                    "blob(s) that are too long to scan safely in "
                    f"{p.relative_to(staged_root)}: {blobs[:5]}; fix the text "
                    "extraction, e.g. re-extract the PDF with proper cell "
                    "separators"
                )
            blobs = sorted({blob for blob, _ in glued})
            raise StagingError(
                "redacted staging cannot safely redact multi-dot numeric blob(s) "
                f"in {p.relative_to(staged_root)}: {blobs[:5]}; fix the text "
                "extraction, e.g. re-extract the PDF with proper cell separators"
            )
        redacted, k = redact_text(original, manifest)
        # Unicode-spelled targets AFTER ordinary redaction (Codex [medium],
        # round 5: checking the ORIGINAL text failed closed on files whose
        # ASCII targets redact fine but which carry any unrelated Unicode
        # digit — the invariant is about the FINAL staged bytes, so scan the
        # normalized view of what would actually be staged; the ASCII
        # rewriter never touches a Unicode spelling, so a true Unicode-
        # spelled target always survives to be caught here).
        normalized = _decimal_digit_scan_view(redacted)
        if normalized != redacted:
            normalized_hits = _scan_text(normalized, manifest)
            if normalized_hits:
                raise StagingError(
                    "redacted staging cannot safely redact Unicode-decimal "
                    "spelling(s) visible after digit normalization in "
                    f"{p.relative_to(staged_root)}: {normalized_hits[:5]}; "
                    "replace Unicode digits with ASCII or fix the text extraction"
                )
        if k:  # only rewrite when something was actually redacted
            p.write_bytes(redacted.encode(encoding))

    leaks = find_leaks(staged_root, manifest)
    if leaks:
        glued_leaks = [
            (relpath, token)
            for relpath, token in leaks
            if token.startswith("multi-dot numeric blob ")
        ]
        if glued_leaks:
            raise StagingError(
                "redacted staging cannot safely redact multi-dot numeric blob(s): "
                f"{glued_leaks[:5]}; fix the text extraction, e.g. re-extract "
                "the PDF with proper cell separators"
            )
        raise StagingError(
            f"redacted staging still leaks {len(leaks)} value(s) on text "
            f"surfaces / path names: {leaks[:5]}"
        )

    # Any reported value in a raw data matrix fails closed unless the fixture
    # certified its magnitude AND data-relative relpath glob as a legitimate
    # coincidence AND the containing file is bulk-sized raw data; a literal span
    # always fails closed. No global magnitude waiver — a single-cell result
    # table must not slip by.
    span_hits: list[tuple[str, str]] = []
    value_hits: list[tuple[str, str]] = []
    outside_glob_hits: list[tuple[str, str, list[str]]] = []
    nonbulk_allowed_hits: list[tuple[str, str, int]] = []
    for relpath, token, kind, numeric_cells in find_data_coincidences(
        staged_root, manifest
    ):
        if kind == "span":
            span_hits.append((relpath, token))
            continue
        try:
            magnitude = abs(float(token))
        except ValueError:
            # A value-kind hit should carry a concrete numeric spelling. If a
            # detector cannot provide one, fail closed rather than guessing.
            span_hits.append((relpath, token))
            continue
        certified_globs = _certified_allowance_globs(manifest, magnitude)
        if not certified_globs:
            value_hits.append((relpath, token))
            continue
        data_relpath = _data_relative_hit_path(relpath)
        if not _matching_allowance_globs(manifest, magnitude, data_relpath):
            outside_glob_hits.append((relpath, token, certified_globs))
        elif numeric_cells < _ALLOW_BULK_MIN_NUMERIC_CELLS:
            nonbulk_allowed_hits.append((relpath, token, numeric_cells))
    if span_hits:
        raise StagingError(
            f"redacted staging: redacted span leaked into data file(s): {span_hits[:5]}"
        )
    if value_hits:
        raise StagingError(
            "redacted staging: reported value(s) in data file(s) not certified "
            f"via allow_data_values: {value_hits[:5]}"
        )
    if outside_glob_hits:
        raise StagingError(
            "redacted staging: certified reported value(s) found in data file(s) "
            "outside every certified allow_data_values glob "
            f"(relpath is relative to {DATA_DIRNAME}/): {outside_glob_hits[:5]}"
        )
    if nonbulk_allowed_hits:
        raise StagingError(
            "redacted staging: allowed reported value(s) found in data file(s) "
            "too small to certify as bulk raw data "
            f"(threshold {_ALLOW_BULK_MIN_NUMERIC_CELLS} numeric cells): "
            f"{nonbulk_allowed_hits[:5]}"
        )


def extract_paper_text(pdf: Path, out_txt: Path) -> Path:
    """Extract the paper's text (a TRUSTED preprocessing step, outside the
    contamination boundary — it touches only the paper itself).

    Uses ``pypdf`` when importable; otherwise raises with instructions. The
    output is what gets staged as ``paper.txt``.
    """
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover - env-dependent
        raise StagingError(
            "pypdf is required to extract paper text (uv add --group dev pypdf), "
            "or pass a pre-extracted paper.txt"
        ) from e
    reader = PdfReader(str(pdf))
    pages = [page.extract_text() or "" for page in reader.pages]
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n\n".join(pages), encoding="utf-8")
    return out_txt
