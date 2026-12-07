"""``ara-step2`` CLI: run reproduction modules and assess them.

``run --canned <fixture>`` (M0) executes the fixture's ``canned_module.py``
against real data and against a perturbed copy, then feeds both to ``assess``
(the perturbed run powers the anti-hardcode check). ``assess`` re-scores
already-collected record JSON without re-executing.

``synth`` (M1) is the LIVE path: stage the paper+scaffold+data (arm A), let a
model synthesize ``module.py`` through the confined tool loop, execute it in
the Docker sandbox on real and perturbed data, and assess. The sandbox is a
hard gate: ``synth`` refuses to run without a reachable Docker daemon (A8).
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import re
import sys
import tempfile
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .assess import (
    Assessment,
    assess,
    assess_multi,
    scan_source_for_oracle_literals,
    seed_repeat_consistent,
)
from .compare import compare_records
from .execute import (
    ExecuteResult,
    execute_canned,
    execute_sandboxed,
    perturb_data_dir,
    perturbation_changed_data,
)
from .sandbox_docker import CONTAINER_STAGED, MODULE_NAME

CANNED_MODULE_NAME = "canned_module.py"
ORACLE_NAME = "oracle.json"
REQUIREMENTS_NAME = "requirements.lock"
VERDICT_ORDER = (
    "reproducible",
    "paper_misreported",
    "faithful_to_flawed",
    "irreproducible",
)
VERDICT_INDEX = {verdict: i for i, verdict in enumerate(VERDICT_ORDER)}
FLAWED_VERDICTS = frozenset({"paper_misreported", "faithful_to_flawed"})
LEAK_GRADED_THRESHOLD = 0.1
# Typed attestation the `report` command stamps onto a report ONLY when its
# ranked C-arm carries proven synth provenance; `rank` requires it before it
# will trust any report-level metadata (Codex round-7 [high]). Versioned so the
# rank/report contract can evolve without silently accepting an older shape.
REPORT_SCHEMA = "ara-step2/benchmark-report@1"
REASONING_EFFORT_CHOICES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class _RankRow:
    paper_id: str
    verdict: str
    score_c_redacted: float | None
    score_c: float | None
    leak_c_graded: float | None
    flags: tuple[str, ...]
    sort_score: float


def _load_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_oracle(path: str | Path) -> dict:
    """Load an oracle for the RUN path, refusing an unpromoted draft.

    ``extract-oracle`` writes a top-level ``"_draft"`` marker; its presence —
    with ANY value, the exact-key policy — means no human has finished the
    review, so renaming the file to oracle.json must not be enough to feed it
    to a run (M4: the draft is never auto-consumed)."""
    oracle = _load_json(path)
    if not isinstance(oracle, dict):
        raise SystemExit(f"oracle.json is not an object: {path}")
    if "_draft" in oracle:
        raise SystemExit(
            f"{path} carries the _draft marker written by extract-oracle; "
            "review every value against the paper and DELETE the _draft key "
            "to promote it — a draft is never consumed by the run path"
        )
    return oracle


# Sentinel / placeholder paper ids that MEAN "no identity" and must never become
# a real, rankable id. extract-oracle writes "UNKNOWN" when neither the flag nor
# the paper text yields one (extract_oracle.py); once promoted that would
# otherwise flow into assessment.json and be ranked as a paper (Codex round-5).
# Round-7/8 [high]: other no-identity placeholders (N/A, None, null, "not
# stated", TBD, ...) and their PUNCTUATION variants (N.A., n-a, not_available,
# "not stated.") must fail closed the same way. Entries are the ALPHANUMERIC
# canonical form (NFKC, upper-cased, every non-alphanumeric char removed), so a
# single membership test catches every separator/spacing/casing variant.
# A positive arXiv/DOI-only format allowlist was considered and rejected: this
# project's own fixture ids (e.g. "sgai_2606_28444") are neither an arXiv id nor
# a DOI, so a strict format check would reject legitimate identities. A tighter
# positive check scoped to the accepted id families is future work.
_PLACEHOLDER_PAPER_IDS = frozenset(
    {
        "UNKNOWN",
        "NA",
        "NAN",
        "NONE",
        "NIL",
        "NULL",
        "NOID",
        "MISSING",
        "PENDING",
        "TBD",
        "TBA",
        "TODO",
        "XXX",
        "PLACEHOLDER",
        "ANON",
        "ANONYMOUS",
        "REDACTED",
        "WITHHELD",
        "UNSET",
        "UNSPECIFIED",
        "UNTITLED",
        # the open-ended "not <x>" no-identity family
        "NOTSET",
        "NOTGIVEN",
        "NOTKNOWN",
        "NOTFOUND",
        "NOTSTATED",
        "NOTREPORTED",
        "NOTPROVIDED",
        "NOTASSIGNED",
        "NOTSPECIFIED",
        "NOTAVAILABLE",
        "NOTAPPLICABLE",
        "NOTDETERMINED",
    }
)


def _clean_paper_id(value: object) -> str | None:
    """A real paper_id (stripped), or None for missing / whitespace-only /
    placeholder ids. Used at EVERY identity boundary so a sentinel can never be
    treated as a rankable identity. Matching is punctuation-insensitive: the id
    is NFKC-normalized, upper-cased, and reduced to alphanumerics only, so
    "N/A", "N.A.", "n-a", "not_available", "not stated." all collapse onto the
    same placeholder token. An id with no alphanumeric character (e.g. "-",
    "--", "?") is not an identity either."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    canonical = "".join(
        ch for ch in unicodedata.normalize("NFKC", stripped).upper() if ch.isalnum()
    )
    if not canonical or canonical in _PLACEHOLDER_PAPER_IDS:
        return None
    return stripped


def _paper_id_from_oracle(oracle: Mapping[str, object]) -> str | None:
    return _clean_paper_id(oracle.get("paper_id"))


def _extra_records_from_runs(
    runs: Sequence[object], oracle: dict
) -> list[dict[str, object]]:
    """Descriptive-only unmatched records from real run outputs.

    Extras are never fed back into assess()/cell_score denominators. For
    multi-run assessments, values are averaged over runs that emitted the extra
    key so the JSON keeps the same single-value shape as scored cells.
    """
    by_key: dict[tuple[str, int, str, str], list[float]] = {}
    for records in runs:
        comp = compare_records(records, oracle)
        for key in comp.extra_record_keys:
            value = comp.record_values.get(key)
            if value is not None:
                by_key.setdefault(key, []).append(value)
    out: list[dict[str, object]] = []
    for key in sorted(by_key):
        values = by_key[key]
        dataset, horizon, metric, scale = key
        out.append(
            {
                "dataset": dataset,
                "horizon": horizon,
                "metric": metric,
                "scale": scale,
                "value": sum(values) / len(values),
            }
        )
    return out


def _assessment_dict(
    a: Assessment,
    *,
    extra_records: Sequence[Mapping[str, object]] = (),
    paper_id: str | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "outcome": a.outcome.value,
        "hardcode_suspect": a.hardcode_suspect,
        "hardcode_inconclusive": a.hardcode_inconclusive,
        "structurally_ok": a.structurally_ok,
        "reasons": list(a.reasons),
        "cells": [asdict(c) for c in a.cells],
        "extra_records": [dict(r) for r in extra_records],
    }
    if paper_id is not None:
        result["paper_id"] = paper_id
    return result


def _emit(result: dict[str, object]) -> int:
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if result["outcome"] == "reproducible" else 1


def _method_class(oracle: dict) -> str:
    """The fixture's declared method class, validated EXACTLY (Codex [high]
    round 5): a missing or drifted value must not silently downgrade to
    deterministic — that would stop passing --seed, stage the wrong brief,
    and disarm the same-seed repeat guard (fail-open)."""
    value = oracle.get("method_class")
    if value in ("deterministic", "stochastic"):
        return str(value)
    raise SystemExit(
        f"oracle method_class must be 'deterministic' or 'stochastic', got {value!r}"
        " (ara-step2 detect-method-class can PROPOSE one from the paper text;"
        " a human must write it into oracle.json)"
    )


def _task_shape(oracle: dict) -> str:
    """The fixture's declared task shape, validated EXACTLY when present.

    Missing means ``forecasting`` so every promoted Step-2 oracle keeps its
    original contract. A typo must fail closed because this value changes the
    staged record vocabulary the agent sees; silently treating an unknown task
    as forecasting would put a tabular paper back on the wrong schema story.
    """
    value = oracle.get("task_shape", "forecasting")
    if value in ("forecasting", "tabular"):
        return str(value)
    raise SystemExit(
        f"oracle task_shape must be 'forecasting' or 'tabular', got {value!r}"
    )


def _runs_and_seeds(oracle: dict, runs_arg: int) -> tuple[int, list[int | None]]:
    """Resolve ``--runs`` against the fixture's method class (plan A7/M3).

    Stochastic fixtures get one distinct seed per run (the module contract
    requires ``--seed``); deterministic fixtures never receive a seed (their
    contract doesn't include the flag, and re-running is only a flakiness
    probe)."""
    runs = max(1, runs_arg)
    stochastic = _method_class(oracle) == "stochastic"
    seeds: list[int | None] = [k if stochastic else None for k in range(runs)]
    return runs, seeds


# A conservative package-name shape (Codex [medium]): the declared imports are
# INTERPOLATED into the staged TASK.md of every arm, so free text here would be
# a prompt-injection surface (paper identity, target hints, audit instructions)
# that numeric redaction cannot catch. Names only, no whitespace, bounded.
_IMPORT_NAME_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9._-]{0,62}[A-Za-z0-9])?$")


def _fixture_imports(oracle: dict) -> tuple[str, ...]:
    """The fixture-declared import stack for the brief (package NAMES only;
    defaults to the closed-form stack). Fail closed on anything not shaped
    like a package name — the value lands verbatim on a staged surface."""
    from .staging import DEFAULT_IMPORTS

    raw = oracle.get("imports")
    if raw is None:
        return DEFAULT_IMPORTS
    if not isinstance(raw, list) or not all(
        isinstance(x, str) and _IMPORT_NAME_RE.fullmatch(x) for x in raw
    ):
        raise SystemExit(
            "oracle 'imports' must be a list of package names "
            "(letters/digits/._- only; they are staged into TASK.md)"
        )
    return tuple(raw)


def _run_canned(args: argparse.Namespace) -> int:
    fixture = Path(args.canned)
    oracle = _load_oracle(fixture / ORACLE_NAME)
    module = fixture / CANNED_MODULE_NAME
    data_dir = Path(args.data)
    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="ara-step2-"))
    work.mkdir(parents=True, exist_ok=True)

    runs, seeds = _runs_and_seeds(oracle, args.runs)
    _task_shape(oracle)  # validate the optional oracle key on the verdict path
    perturbed_data = perturb_data_dir(data_dir, work / "perturbed_data")
    perturbation_ineffective = not perturbation_changed_data(data_dir, perturbed_data)
    runs_real: list[object] = []
    runs_perturbed: list[object] = []
    run_errors: list[str] = []
    for k, seed in enumerate(seeds):
        tag = "" if runs == 1 else f"_{k}"
        real = execute_canned(
            module,
            data_dir,
            work / f"real{tag}.json",
            work / f"staged_real{tag}",
            timeout_s=args.timeout,
            python=args.python,
            seed=seed,
        )
        perturbed = execute_canned(
            module,
            perturbed_data,
            work / f"perturbed{tag}.json",
            work / f"staged_perturbed{tag}",
            timeout_s=args.timeout,
            python=args.python,
            seed=seed,
        )
        runs_real.append(real.records)
        runs_perturbed.append(perturbed.records)
        if real.error:
            run_errors.append(f"real run{tag or ' 0'} error: {real.error}")
        if perturbed.error:
            run_errors.append(f"perturbed run{tag or ' 0'} error: {perturbed.error}")

    # Seed-contract guard (Codex [high], rounds 2-3): repeat EVERY scored seed
    # on the SAME real data — a compliant module reproduces identical records;
    # a module that ignores --seed for ANY seed (entropy-dressed memorization,
    # incl. the seed-conditional variant that behaves only for seed 0) drifts
    # and the guard fail-closes the whole assessment.
    seed_violated = False
    if seeds[0] is not None:
        for k, seed in enumerate(seeds):
            repeat = execute_canned(
                module,
                data_dir,
                work / f"real_repeat_{k}.json",
                work / f"staged_real_repeat_{k}",
                timeout_s=args.timeout,
                python=args.python,
                seed=seed,
            )
            if not seed_repeat_consistent(runs_real[k], repeat.records):
                seed_violated = True
                break  # one violation already fail-closes the guard

    a = assess_multi(
        runs_real,
        runs_perturbed,
        oracle,
        seed_contract_violated=seed_violated,
        perturbation_ineffective=perturbation_ineffective,
        source_literal_hits=tuple(
            scan_source_for_oracle_literals(
                module.read_text(encoding="utf-8", errors="replace"), oracle
            )
        ),
    )
    result = _assessment_dict(
        a,
        extra_records=_extra_records_from_runs(runs_real, oracle),
        paper_id=_paper_id_from_oracle(oracle),
    )
    result["runs"] = runs
    reasons = result["reasons"]
    assert isinstance(reasons, list)
    reasons[0:0] = run_errors
    (work / "assessment.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return _emit(result)


# --- errors-only repair channel: closed harness vocabulary (plan A5i) ---------
#
# The synthesized module is UNTRUSTED and model-authored, and the model has
# already read the paper's reported targets from the (intact-arm) paper.txt. So
# ANY module-controlled bytes forwarded to the model — the exit code, an
# unvetted traceback line number, an exception message, even non-digit text —
# are a covert channel: the module computes its metric and encodes it (``sys.exit(
# round(mse*100))``; ``exec("\n"*int(mse*1e6)+"raise")`` to forge a frame line
# number; ``ValueError("".join("ABCDE…"[d] for d in str(mse)))`` to dodge a
# digit filter), the model reads it back through the repair channel, and tunes
# the pipeline toward the target — a tune-to-the-answer that the data-
# perturbation check cannot catch (the tuned module stays data-dependent).
# Redacting digits is unwinnable whack-a-mole because the module controls
# unbounded stderr entropy. So the repair feedback is assembled ONLY from
# HARNESS-derived facts and a CLOSED vocabulary: a coarse failure category, and
# — as genuinely useful repair hints — the exception TYPE and, for OSError,
# the errno, each surfaced only if it is in a fixed whitelist (a forged
# whitelisted type conveys at most ~a few bits per round while sacrificing all
# real repair signal; documented residual). The channel may also surface the
# model's own module.py source line, but quoted bytes come from the harness's
# copy of that model-authored file, never from stderr. A forging module can at
# most SELECT which in-range line to blame (e.g. exec/compile with the exact
# staged path); frames naming any other file and out-of-range lines are
# ignored. No raw exit code, no module message body ever crosses the boundary.

# Standard exception classes worth telling the model about — a genuine bug
# report (wrong dict key, unavailable dep, bad path) without any free text. A
# type not in this set is reported generically (a custom class name is itself a
# module-authored string).
_EXC_WHITELIST = frozenset(
    {
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "BufferError",
        "EOFError",
        "FileExistsError",
        "FileNotFoundError",
        "FloatingPointError",
        "ImportError",
        "IndentationError",
        "IndexError",
        "IsADirectoryError",
        "KeyError",
        "MemoryError",
        "ModuleNotFoundError",
        "NameError",
        "NotADirectoryError",
        "NotImplementedError",
        "OSError",
        "OverflowError",
        "PermissionError",
        "RecursionError",
        "RuntimeError",
        "StopIteration",
        "SyntaxError",
        "TabError",
        "TypeError",
        "UnboundLocalError",
        "UnicodeDecodeError",
        "UnicodeEncodeError",
        "ValueError",
        "ZeroDivisionError",
    }
)
# errno values we translate to a fixed phrase (the demo's only repair need was
# EROFS — "you wrote to the read-only mount"). errno is an OS-defined closed
# set and the mapping is harness-owned, so no module text rides along.
_ERRNO_PHRASES = {
    errno.EROFS: "read-only filesystem",
    errno.ENOENT: "no such file or directory",
    errno.EACCES: "permission denied",
    errno.EPERM: "operation not permitted",
    errno.ENOSPC: "no space left on device",
    errno.EISDIR: "is a directory",
    errno.ENOTDIR: "not a directory",
    errno.EEXIST: "file already exists",
}
# A traceback's exception line is unindented and takes two forms: with a
# message (``ExceptionType: message``) or bare, for a message-less raise
# (``raise ValueError`` / ``assert False`` -> just ``ValueError`` /
# ``AssertionError`` on its own line). Match both — ``[ \t]*`` (not ``\s*``, so
# it never spans a newline) then a colon or end-of-line. The type may be dotted
# (``socket.timeout``); we read only the type name, and only whitelisted names
# are ever surfaced, so accepting the bare form adds no channel.
_EXC_LINE_RE = re.compile(r"^([A-Za-z_][\w.]*)[ \t]*(?::|$)", re.MULTILINE)
_ERRNO_RE = re.compile(r"\[Errno (\d{1,6})\]")


def _safe_exception_summary(stderr: str) -> str | None:
    """Extract a CLOSED-vocabulary hint from module-authored stderr, or None.

    Returns at most ``"<WhitelistedType>"`` (optionally ``" (<errno phrase>)"``
    for OSError). Never returns module free text, numbers, paths, or line
    numbers — the module controls stderr, so only harness-whitelisted tokens
    may cross the repair boundary."""
    last_type: str | None = None
    last_line = ""
    for m in _EXC_LINE_RE.finditer(stderr):
        name = m.group(1).rsplit(".", 1)[-1]  # dotted -> bare class name
        if name in _EXC_WHITELIST:
            last_type = name
            # Capture the rest of that line only to read a bracketed errno.
            eol = stderr.find("\n", m.end())
            last_line = stderr[m.end() : (eol if eol != -1 else len(stderr))]
    if last_type is None:
        return None
    if last_type in ("OSError", "PermissionError", "FileNotFoundError"):
        em = _ERRNO_RE.search(last_line)
        if em:
            phrase = _ERRNO_PHRASES.get(int(em.group(1)))
            if phrase:
                return f"{last_type} ({phrase})"
    return last_type


def _module_frame_hint(stderr: str, module_source: str) -> str | None:
    """Return a harness-quoted module.py source line from a staged traceback.

    The traceback only selects an in-range line number. The quoted bytes are
    read from the harness's current copy of module.py, never from stderr.
    """
    module_path = re.escape(f"{CONTAINER_STAGED}/{MODULE_NAME}")
    # {1,7} + no-digit lookahead: a longer module-controlled digit run never
    # matches (fail closed) — unbounded int() would raise past Python's
    # 4300-digit str-to-int conversion limit, letting stderr crash the harness.
    frame_re = re.compile(
        rf'^[ \t]*File "{module_path}", line ([0-9]{{1,7}})(?![0-9])(?=,|\s|$)',
        re.MULTILINE,
    )
    last_line_no: int | None = None
    for match in frame_re.finditer(stderr):
        last_line_no = int(match.group(1))
    if last_line_no is None:
        return None

    source_lines = module_source.splitlines()
    if not 1 <= last_line_no <= len(source_lines):
        return None
    quoted = source_lines[last_line_no - 1].strip()[:160]
    if not quoted:
        return None
    return f"at module.py line {last_line_no}: {quoted}"


def _error_feedback(res: ExecuteResult, module_source: str | None = None) -> str:
    """Map a failed execution onto the ERRORS-ONLY repair channel (plan A5i).

    Carries ONLY harness-derived facts + closed repair hints — never the exit
    code, stdout, the records, the oracle, or any stderr-derived module-authored
    bytes (see the module note above)."""
    if res.error and res.error.startswith("sandbox_setup:"):
        # Safe to relay verbatim: this value can only originate from the
        # harness-authored SandboxRun.setup_error (never from module stderr —
        # _collect refuses to classify from module-authored bytes).
        return res.error
    if res.timed_out:
        return "module timed out (took too long to run)"
    if res.returncode != 0:
        hint = _safe_exception_summary(res.stderr or "")
        frame = (
            _module_frame_hint(res.stderr or "", module_source)
            if module_source is not None
            else None
        )
        base = "module exited with an error"
        if hint and frame:
            return f"{base} ({hint}; {frame})"
        if hint:
            return f"{base} ({hint})"
        if frame:
            return f"{base} ({frame})"
        return base
    if not res.wrote_output:
        return "module exited cleanly but wrote no output file at the --out path"
    if res.error:
        # Harness-derived structural verdict; map to a fixed category so a
        # library message that echoed module bytes (or positions) never leaks.
        return f"module output rejected: {_output_error_category(res.error)}"
    return "unknown execution failure"


def _output_error_category(error: str) -> str:
    """Collapse ``execute._collect``'s ``kind:detail`` error to a fixed phrase
    (the detail may embed module-controlled bytes/positions — drop it)."""
    kind = error.split(":", 1)[0]
    return {
        "invalid_json": "output was not valid JSON",
        "output_not_a_list": "output was not a JSON list",
        "output_too_large": "output file was too large",
        "no_output": "no output file was written",
        "timed_out": "module timed out",
    }.get(kind, "output was invalid")


def _validate_arm_args(args: argparse.Namespace) -> None:
    """Refuse arm/flag combinations up front: every arm's staged surface is
    exactly its definition (plan A6) — an extra input silently accepted would
    quietly turn arm B or C back into arm A."""
    if args.arm == "A":
        missing = [
            flag
            for flag, value in (
                ("--paper-txt", args.paper_txt),
                ("--scaffold", args.scaffold),
            )
            if not value
        ]
        if missing:
            raise SystemExit(f"arm A requires {' and '.join(missing)}")
    elif args.arm == "B":
        if not args.scaffold:
            raise SystemExit("arm B requires --scaffold")
        if args.paper_txt:
            raise SystemExit("arm B is scaffold-only: do not pass --paper-txt")
        if args.profile:
            # A real profile.json names the paper (title, pdf_path, source
            # quotes) — a paper-identity beacon arm B must never stage.
            raise SystemExit("arm B is scaffold-only: do not pass --profile")
    elif args.arm == "C":
        if not args.paper_txt:
            raise SystemExit("arm C requires --paper-txt")
        if args.scaffold:
            raise SystemExit("arm C is paper-only: do not pass --scaffold")
        if args.profile:
            raise SystemExit("arm C is paper-only: do not pass --profile")
    elif args.arm == "D":
        if not args.profile:
            raise SystemExit("arm D requires --profile")
        if args.paper_txt:
            raise SystemExit("arm D is profile-only: do not pass --paper-txt")
        if args.scaffold:
            raise SystemExit("arm D is profile-only: do not pass --scaffold")
    elif args.arm == "E":
        missing = [
            flag
            for flag, value in (
                ("--paper-txt", args.paper_txt),
                ("--profile", args.profile),
            )
            if not value
        ]
        if missing:
            raise SystemExit(f"arm E requires {' and '.join(missing)}")
        if args.scaffold:
            raise SystemExit("arm E is paper+profile: do not pass --scaffold")


_ALLOW_DATA_VALUE_SYNTAX = (
    "--allow-data-value requires VALUE@GLOB syntax, e.g. "
    "--allow-data-value '89.0@Fashion-MNIST.csv'; bare VALUE is not allowed"
)


def _parse_allow_data_value(raw: str) -> tuple[float, str]:
    value_text, sep, glob = raw.partition("@")
    if not sep:
        raise SystemExit(_ALLOW_DATA_VALUE_SYNTAX)
    if not value_text:
        raise SystemExit(_ALLOW_DATA_VALUE_SYNTAX)
    if not glob:
        raise SystemExit(_ALLOW_DATA_VALUE_SYNTAX)
    try:
        value = float(value_text)
    except ValueError as exc:
        raise SystemExit(_ALLOW_DATA_VALUE_SYNTAX) from exc
    if not math.isfinite(value):
        raise SystemExit("--allow-data-value VALUE must be finite")
    return value, glob


def _reasoning_style_payload(args: argparse.Namespace) -> bool:
    model = str(args.model).lower()
    return args.reasoning_effort is not None or model.startswith(
        ("gpt-5", "o1", "o1-", "o3", "o3-", "o4", "o4-")
    )


def _synth_cmd(args: argparse.Namespace) -> int:
    from .model_client import ModelClient
    from .sandbox_docker import (
        build_image,
        docker_available,
        docker_image_available,
        sandbox_probe,
    )
    from .staging import (
        RedactionManifest,
        StagedInputs,
        redaction_manifest_from_oracle,
        stage_arm_a,
        stage_arm_b,
        stage_arm_c,
        stage_arm_d,
        stage_arm_e,
    )
    from .synth import RunFeedback, SynthConfig, ToolDispatcher, synthesize

    # Start of the whole command: total_seconds spans staging + synth + eval.
    run_started = time.monotonic()
    fixture = Path(args.fixture)
    oracle = _load_oracle(fixture / ORACLE_NAME)

    _validate_arm_args(args)
    allow_data_values = tuple(
        _parse_allow_data_value(raw) for raw in args.allow_data_value
    )

    redact: RedactionManifest | None = None
    if args.redact:
        redact = redaction_manifest_from_oracle(
            oracle, allow_data_values=allow_data_values
        )
    elif allow_data_values:
        raise SystemExit("--allow-data-value only applies to the --redact arm")
    runs, seeds = _runs_and_seeds(oracle, args.runs)
    stochastic = _method_class(oracle) == "stochastic"
    task_shape = _task_shape(oracle)
    imports = _fixture_imports(oracle)
    if args.read_chunk_bytes < 256:
        raise SystemExit("--read-chunk-bytes must be >= 256")
    if (args.price_in_per_mtok is None) != (args.price_out_per_mtok is None):
        raise SystemExit(
            "--price-in-per-mtok and --price-out-per-mtok must be provided together"
        )
    if (
        args.price_in_per_mtok is not None
        and (not math.isfinite(args.price_in_per_mtok) or args.price_in_per_mtok < 0)
    ) or (
        args.price_out_per_mtok is not None
        and (not math.isfinite(args.price_out_per_mtok) or args.price_out_per_mtok < 0)
    ):
        raise SystemExit("--price-in-per-mtok and --price-out-per-mtok must be >= 0")
    if args.reasoning_effort and args.backend == "local":
        # Synth always uses function tools. Frontier routes this combination to
        # the Responses API; the cloud backend passes reasoning_effort straight
        # through on Chat Completions (Ollama-style servers accept it with
        # tools — validated live 2026-07-16; unknown values 400 server-side).
        # Local llama-server implements neither, so fail before staging model
        # traffic: local reasoning depth is set serve-side
        # (--chat-template-kwargs) and expressed as native think tokens.
        raise SystemExit(
            "--reasoning-effort cannot be honored with --backend local: "
            "synth uses function tools, and local servers implement neither "
            "the Responses API nor reasoning_effort on Chat Completions. Set "
            "the model's reasoning depth server-side instead."
        )
    _EFFORT_BY_BACKEND = {
        # frontier follows the OpenAI Responses vocabulary ("none" already
        # normalized to omission above); cloud follows the Ollama
        # chat-completions vocabulary (probed live 2026-07-16: unknown values
        # 400 server-side, but fail here before staging model traffic).
        "frontier": {"minimal", "low", "medium", "high", "xhigh"},
        "cloud": {"none", "low", "medium", "high", "max"},
    }
    if args.reasoning_effort is not None and args.backend in _EFFORT_BY_BACKEND:
        allowed = _EFFORT_BY_BACKEND[args.backend]
        if args.reasoning_effort not in allowed:
            raise SystemExit(
                f"--reasoning-effort {args.reasoning_effort!r} is not in "
                f"--backend {args.backend}'s vocabulary: valid values are "
                f"{sorted(allowed)}"
            )
    if args.temperature is not None:
        if not math.isfinite(args.temperature) or not 0.0 <= args.temperature <= 2.0:
            raise SystemExit("--temperature must be a finite value in [0, 2]")
        if args.backend != "cloud" and _reasoning_style_payload(args):
            # The reasoning payload shapes (frontier Responses, reasoning-model
            # Chat Completions) OMIT temperature; an explicit pin there would
            # be silently dropped, so refuse before staging model traffic
            # (mirrors the local reasoning-effort refusal above).
            raise SystemExit(
                "--temperature cannot be honored on this route: the reasoning "
                "payload omits temperature. Only cloud and plain payload "
                "routes send it; drop the flag to run this lane."
            )

    if not docker_available():
        raise SystemExit(
            "Docker daemon unreachable — the sandbox is a hard M1 gate (plan A8); "
            "live synthesis will not run without it"
        )
    image = args.image
    if args.build_image:
        lock = fixture / REQUIREMENTS_NAME
        build = build_image(lock, tag=image)
        if build.returncode != 0:
            raise SystemExit(f"image build failed:\n{build.stderr[-2000:]}")
    elif not docker_image_available(image):
        raise SystemExit(
            f"docker image {image!r} is missing — run synth with --build-image "
            "or build/pull the image before starting synthesis"
        )
    probe = sandbox_probe(image, memory=args.memory, cpus=args.cpus)
    if probe.returncode != 0 or probe.timed_out:
        detail = probe.stderr[-500:] if probe.stderr else probe.stdout[-500:]
        reason = "timed out" if probe.timed_out else f"exit {probe.returncode}"
        message = (
            "sandbox probe failed: docker cannot start a container with "
            f"--cpus {args.cpus} --memory {args.memory} ({reason}) — "
            "if using colima, resize the VM: colima stop && colima start "
            "--cpu <n> --memory <gb>"
        )
        if detail:
            message = f"{message}\n{detail}"
        raise SystemExit(message)

    if args.work:
        work = Path(args.work)
    else:
        # Under the project, not the system temp dir: (a) a colima/Docker
        # Desktop VM bind-mounts only shared paths (typically $HOME — the
        # macOS /var/folders temp tree mounts EMPTY inside the container);
        # (b) the run's transcript + assessment are durable evidence and
        # belong in the project tree.
        runs_dir = Path("out") / "step2_runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="run-", dir=runs_dir))
    work.mkdir(parents=True, exist_ok=True)
    staged: StagedInputs
    if args.arm == "A":
        staged = stage_arm_a(
            paper_txt=Path(args.paper_txt),
            scaffold=Path(args.scaffold),
            data_dir=Path(args.data),
            dest=work / "staged",
            profile=Path(args.profile) if args.profile else None,
            redact=redact,
            stochastic=stochastic,
            task_shape=task_shape,
            imports=imports,
        )
    elif args.arm == "B":
        staged = stage_arm_b(
            scaffold=Path(args.scaffold),
            data_dir=Path(args.data),
            dest=work / "staged",
            redact=redact,
            stochastic=stochastic,
            task_shape=task_shape,
            imports=imports,
        )
    elif args.arm == "C":
        staged = stage_arm_c(
            paper_txt=Path(args.paper_txt),
            data_dir=Path(args.data),
            dest=work / "staged",
            redact=redact,
            stochastic=stochastic,
            task_shape=task_shape,
            imports=imports,
        )
    elif args.arm == "D":
        staged = stage_arm_d(
            profile=Path(args.profile),
            data_dir=Path(args.data),
            dest=work / "staged",
            redact=redact,
            stochastic=stochastic,
            task_shape=task_shape,
            imports=imports,
        )
    elif args.arm == "E":
        staged = stage_arm_e(
            paper_txt=Path(args.paper_txt),
            profile=Path(args.profile),
            data_dir=Path(args.data),
            dest=work / "staged",
            redact=redact,
            stochastic=stochastic,
            task_shape=task_shape,
            imports=imports,
        )
    else:  # _validate_arm_args guarantees the arm; make a drift loud, not arm C
        raise SystemExit(f"unhandled arm {args.arm!r}")
    module_path = work / "module.py"
    dispatcher = ToolDispatcher(
        staged.root, module_path, read_chunk_bytes=args.read_chunk_bytes
    )
    client = ModelClient.for_backend(
        args.backend,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
    )

    def _run_in_sandbox(
        tag: str, data_dir: Path, seed: int | None = None
    ) -> ExecuteResult:
        return execute_sandboxed(
            module_path,
            data_dir,
            work / f"exec_{tag}",
            work / f"out_{tag}",
            image=image,
            timeout_s=args.timeout,
            memory=args.memory,
            cpus=args.cpus,
            seed=seed,
        )

    def _repair_run() -> RunFeedback:
        # The repair probe uses the first seed so a stochastic module's --seed
        # contract is exercised before the scored runs.
        res = _run_in_sandbox("repair", staged.data_dir, seed=seeds[0])
        if res.ok:
            return RunFeedback(ok=True)
        try:
            module_source = module_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            module_source = None
        return RunFeedback(ok=False, detail=_error_feedback(res, module_source))

    config = SynthConfig(
        max_calls=args.max_calls,
        max_repairs=args.max_repairs,
        repair=not args.one_shot,
        call_timeout_s=args.call_timeout,
        max_tokens=args.max_tokens,
        temperature=0.2 if args.temperature is None else args.temperature,
        reasoning_effort=args.reasoning_effort,
    )
    synth_started = time.monotonic()
    synth_result = synthesize(
        client,
        dispatcher,
        staged.task.read_text(encoding="utf-8"),
        run_module=None if args.one_shot else _repair_run,
        work_dir=work,
        config=config,
    )
    synth_seconds = round(time.monotonic() - synth_started, 1)
    estimated_cost_usd = None
    if args.price_in_per_mtok is not None and args.price_out_per_mtok is not None:
        estimated_cost_usd = round(
            synth_result.total_input_tokens / 1_000_000 * args.price_in_per_mtok
            + synth_result.total_output_tokens / 1_000_000 * args.price_out_per_mtok,
            4,
        )
    meta = {
        "backend": args.backend,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "read_chunk_bytes": args.read_chunk_bytes,
        "synth_status": synth_result.status,
        "model_calls": synth_result.model_calls,
        "repairs_used": synth_result.repairs_used,
        "total_input_tokens": synth_result.total_input_tokens,
        "total_output_tokens": synth_result.total_output_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "notes": synth_result.notes,
        "one_shot": bool(args.one_shot),
        "arm": args.arm,
        "redacted": redact is not None,
        "allow_data_values": list(args.allow_data_value),
        "runs": runs,
        "stochastic": stochastic,
        # Wall-clock phase timing (seconds). eval/total and eval_status are
        # filled in after the evaluation legs run and synth_meta.json is
        # rewritten; they stay null here and on the no-module early exit, where
        # no evaluation happens.
        "synth_seconds": synth_seconds,
        "eval_seconds": None,
        "total_seconds": None,
        "eval_status": None,
    }
    if args.price_in_per_mtok is not None and args.price_out_per_mtok is not None:
        meta["price_in_per_mtok"] = args.price_in_per_mtok
        meta["price_out_per_mtok"] = args.price_out_per_mtok
    if args.backend == "cloud" or not _reasoning_style_payload(args):
        # Cloud always sends temperature (the plain payload shape), even with
        # a reasoning_effort riding along - record what was actually sent.
        meta["temperature"] = config.temperature
    (work / "synth_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not module_path.is_file():
        result: dict[str, object] = {
            "outcome": "irreproducible",
            "hardcode_suspect": False,
            "hardcode_inconclusive": True,  # the guard never ran (no module)
            "structurally_ok": False,
            "reasons": [f"synthesis produced no module ({synth_result.status})"],
            "cells": [],
            "extra_records": [],
            "synth": meta,
        }
        paper_id = _paper_id_from_oracle(oracle)
        if paper_id is not None:
            result["paper_id"] = paper_id
        (work / "assessment.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return _emit(result)

    eval_started = time.monotonic()
    # eval_status starts pessimistic and flips to "ok" only if the whole eval
    # phase completes; the finally records timing either way, so a mid-eval
    # failure is distinguishable from a no-module exit (which never runs eval
    # and leaves eval_seconds/eval_status null). Codex [medium].
    eval_status = "error"
    try:
        perturbed_data = perturb_data_dir(staged.data_dir, work / "perturbed_data")
        perturbation_ineffective = not perturbation_changed_data(
            staged.data_dir, perturbed_data
        )
        runs_real: list[object] = []
        runs_perturbed: list[object] = []
        run_errors: list[str] = []
        for k, seed in enumerate(seeds):
            tag = "" if runs == 1 else f"_{k}"
            real = _run_in_sandbox(f"real{tag}", staged.data_dir, seed=seed)
            perturbed = _run_in_sandbox(f"perturbed{tag}", perturbed_data, seed=seed)
            runs_real.append(real.records)
            runs_perturbed.append(perturbed.records)
            if real.error:
                run_errors.append(f"real run{tag or ' 0'} error: {real.error}")
            if perturbed.error:
                run_errors.append(
                    f"perturbed run{tag or ' 0'} error: {perturbed.error}"
                )

        # Seed-contract guard (Codex [high], rounds 2-3): EVERY scored seed is
        # repeated on the same real data and must reproduce identical records,
        # else the guard fail-closes (a seed-conditional module that behaves only
        # for seed 0 is caught by the later repeats).
        seed_violated = False
        if seeds[0] is not None:
            for k, seed in enumerate(seeds):
                repeat = _run_in_sandbox(f"real_repeat_{k}", staged.data_dir, seed=seed)
                if not seed_repeat_consistent(runs_real[k], repeat.records):
                    seed_violated = True
                    break

        a = assess_multi(
            runs_real,
            runs_perturbed,
            oracle,
            seed_contract_violated=seed_violated,
            perturbation_ineffective=perturbation_ineffective,
            source_literal_hits=tuple(
                scan_source_for_oracle_literals(
                    module_path.read_text(encoding="utf-8", errors="replace"), oracle
                )
            ),
        )
        eval_status = "ok"
    finally:
        now = time.monotonic()
        meta["eval_seconds"] = round(now - eval_started, 1)
        meta["total_seconds"] = round(now - run_started, 1)
        meta["eval_status"] = eval_status
        # Rewrite synth_meta.json so it and the embedded copy below agree, and so
        # a failed eval still records how long it ran before raising.
        (work / "synth_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
    result = _assessment_dict(
        a,
        extra_records=_extra_records_from_runs(runs_real, oracle),
        paper_id=_paper_id_from_oracle(oracle),
    )
    result["synth"] = meta
    result["runs"] = runs
    reasons = result["reasons"]
    assert isinstance(reasons, list)
    reasons[0:0] = run_errors
    (work / "assessment.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return _emit(result)


def _report_cmd(args: argparse.Namespace) -> int:
    from .reporting import arm_report, cell_score

    def _load_assessment(
        path: str | None, *, slot: str, arm: str, redacted: bool
    ) -> dict | None:
        """Load one assessment and cross-check the arm/redaction identity the
        synth run recorded into it (red-team P2: every run dir holds an
        identically-named assessment.json, and a swapped file silently flips
        the sign of ``leak`` or relabels ``graph_loss`` as ``scaffold_value``).
        Identity fields are checked only when present, so canned-path or
        pre-M2 assessments (no ``synth`` block / older meta) still load."""
        if not path:
            return None
        data = _load_json(path)
        if not isinstance(data, dict):
            raise SystemExit(f"assessment is not an object: {path}")
        synth = data.get("synth")
        if isinstance(synth, dict):
            if "arm" in synth and synth["arm"] != arm:
                raise SystemExit(
                    f"{slot}: {path} records arm {synth['arm']!r}, expected {arm!r}"
                )
            # Exact boolean (Codex [medium]): truthiness would let a drifted
            # "false"/0/null pass the wrong slot — same policy as cell_score.
            if "redacted" in synth and synth["redacted"] is not redacted:
                raise SystemExit(
                    f"{slot}: {path} records redacted={synth['redacted']!r}, "
                    f"expected {redacted} for this slot"
                )
        return data

    def _assessment_paper_id(assessment: Mapping[str, object] | None) -> str | None:
        if assessment is None:
            return None
        return _clean_paper_id(assessment.get("paper_id"))

    def _first_consistent_paper_id(
        assessments: Sequence[Mapping[str, object] | None],
    ) -> str | None:
        present = [a for a in assessments if a is not None]
        paper_ids = {p for a in present if (p := _assessment_paper_id(a))}
        if len(paper_ids) > 1:
            raise SystemExit(f"assessment paper_id mismatch: {sorted(paper_ids)}")
        # Fail-open guard (Codex round-3): if SOME arms carry a paper_id and
        # others do not, we cannot confirm the missing-ID arm is the same paper —
        # refuse rather than silently produce a rankable single-paper report from
        # possibly-mixed evidence. All-missing returns None (report unrankable).
        if paper_ids and any(_assessment_paper_id(a) is None for a in present):
            raise SystemExit(
                "some supplied arms carry a paper_id and others do not; cannot "
                "confirm same-paper evidence"
            )
        return next(iter(paper_ids), None)

    def _assessment_verdict(assessment: Mapping[str, object] | None) -> str | None:
        """The ranked verdict, but only if the recorded ``outcome`` is CONSISTENT
        with the same score-side gates ``cell_score`` uses (Codex round-9 [high]).

        The harness (``assess._classify``) only reaches a non-irreproducible
        verdict when the run-level gates are clean (structurally ok, not
        hardcode-blocked, not hardcode-inconclusive, non-empty cells), and
        ``reproducible`` additionally requires every cell within paper
        (``cell_score == 1.0``). A stale or hand-edited assessment can carry an
        ``outcome`` that contradicts its own gates (e.g. ``reproducible`` with
        ``hardcode_suspect: true``, which scores 0.0); attesting that would
        promote a gate-failed run into a clean verdict group. So we refuse any
        non-irreproducible verdict whose gates are not clean, and any
        ``reproducible`` whose cells did not all reproduce. ``irreproducible`` is
        always consistent (it is the fail-closed catch-all)."""
        if assessment is None:
            return None
        value = assessment.get("outcome")
        if not (isinstance(value, str) and value in VERDICT_INDEX):
            return None
        if value == "irreproducible":
            return value
        cells = assessment.get("cells")
        gates_clean = (
            assessment.get("hardcode_suspect") is False
            and assessment.get("hardcode_inconclusive") is False
            and assessment.get("structurally_ok") is True
            and isinstance(cells, list)
            and bool(cells)
        )
        if not gates_clean:
            return None
        if value == "reproducible" and cell_score(assessment) != 1.0:
            return None
        return value

    def _has_ranked_provenance(
        assessment: Mapping[str, object] | None, *, redacted: bool
    ) -> bool:
        """True only if ``assessment`` is a SYNTH-produced C-arm run with the
        matching redaction — a recorded ``synth`` block with arm "C" (already
        slot-verified by ``_load_assessment``). Canned / legacy / no-synth
        assessments are NOT a provenanced ranked arm: they may still form a valid
        A6 diagnostic report but can never source rankable benchmark metadata
        (Codex round-6 [critical])."""
        if not isinstance(assessment, Mapping):
            return False
        synth = assessment.get("synth")
        return (
            isinstance(synth, dict)
            and synth.get("arm") == "C"
            and synth.get("redacted") is redacted
        )

    arm_a = _load_assessment(args.arm_a, slot="--arm-a", arm="A", redacted=False)
    arm_b = _load_assessment(args.arm_b, slot="--arm-b", arm="B", redacted=False)
    arm_c = _load_assessment(args.arm_c, slot="--arm-c", arm="C", redacted=False)
    arm_d = _load_assessment(args.arm_d, slot="--arm-d", arm="D", redacted=False)
    arm_e = _load_assessment(args.arm_e, slot="--arm-e", arm="E", redacted=False)
    arm_a_redacted = _load_assessment(
        args.arm_a_redacted, slot="--arm-a-redacted", arm="A", redacted=True
    )
    arm_c_redacted = _load_assessment(
        args.arm_c_redacted, slot="--arm-c-redacted", arm="C", redacted=True
    )
    arm_d_redacted = _load_assessment(
        args.arm_d_redacted, slot="--arm-d-redacted", arm="D", redacted=True
    )
    arm_e_redacted = _load_assessment(
        args.arm_e_redacted, slot="--arm-e-redacted", arm="E", redacted=True
    )
    report = arm_report(
        arm_a=arm_a,
        arm_b=arm_b,
        arm_c=arm_c,
        arm_d=arm_d,
        arm_e=arm_e,
        arm_a_redacted=arm_a_redacted,
        arm_c_redacted=arm_c_redacted,
        arm_d_redacted=arm_d_redacted,
        arm_e_redacted=arm_e_redacted,
    )
    assessments = (
        arm_a,
        arm_b,
        arm_c,
        arm_d,
        arm_e,
        arm_a_redacted,
        arm_c_redacted,
        arm_d_redacted,
        arm_e_redacted,
    )
    # A report is RANKABLE only when its ranked C-arm carries PROVEN synth
    # provenance (Codex round-6 [critical]): the ranked score is
    # reproducibility_score_C_redacted (else _C), so that arm must be a genuine
    # synth C run (recorded arm/redacted), not a canned/legacy/no-synth or
    # wrong-arm assessment. Otherwise the report is still a valid A6 diagnostic
    # but carries NO paper_id/verdict, so `rank` refuses it. This is the root of
    # the identity/verdict guarantees below.
    ranked_arm = arm_c_redacted if arm_c_redacted is not None else arm_c
    ranked_provenanced = _has_ranked_provenance(
        ranked_arm, redacted=arm_c_redacted is not None
    )
    # Identity is always cross-checked (raises on mixed-paper arms) even for an
    # unrankable report. The verdict shares provenance with the ranked score:
    # it comes from the SAME ranked arm, only when that arm is provenanced.
    inferred_paper_id = _first_consistent_paper_id(assessments)
    inferred_verdict = _assessment_verdict(ranked_arm) if ranked_provenanced else None
    # --paper-id and --verdict are ASSERTIONS, never SUPPLIERS (Codex round-4/6):
    # each requires a rankable (provenanced) report with a non-None inferred
    # value AND an exact match; an override can never make unprovenanced,
    # identity-less, or outcome-less evidence rankable.
    if args.paper_id is not None:
        if not ranked_provenanced or inferred_paper_id is None:
            raise SystemExit(
                "--paper-id requires a rankable report: a provenanced ranked "
                "C-arm (synth arm 'C') that carries a paper_id"
            )
        if args.paper_id != inferred_paper_id:
            raise SystemExit(
                f"--paper-id {args.paper_id!r} does not match the assessment "
                f"paper_id {inferred_paper_id!r}"
            )
    if args.verdict is not None:
        if inferred_verdict is None:
            raise SystemExit(
                "--verdict requires a rankable report: a provenanced ranked "
                "C-arm that carries a harness-derived outcome"
            )
        if args.verdict != inferred_verdict:
            raise SystemExit(
                f"--verdict {args.verdict!r} does not match the assessment "
                f"verdict {inferred_verdict!r}"
            )
    if ranked_provenanced and inferred_paper_id is not None:
        report["paper_id"] = inferred_paper_id
    if inferred_verdict is not None:
        report["verdict"] = inferred_verdict
    # Round-7/8 [high]: `rank` aggregates report OUTPUTS and cannot re-derive
    # provenance from them, so without a marker it would trust any file carrying
    # the right-looking fields (a stale pre-provenance report, or a hand-edited
    # one). Stamp a typed attestation ONLY when this report is FULLY rankable:
    # a provenanced ranked C-arm that yielded a real paper_id, a harness-derived
    # verdict, AND a finite ranked score in [0, 1]. Stamping on a partially
    # rankable report (round-8 [high]) would let an operator add the one missing
    # field later and pass `rank` on the strength of a marker that never vouched
    # for that field — a minimal-edit variant of the bypass. The residual — an
    # adversary who fabricates a whole report WITH the marker — is irreducible
    # without the raw assessments (which reports do not carry) and is documented
    # as a limitation in ADR 0008.
    ranked_score = (
        report.get("reproducibility_score_C_redacted")
        if arm_c_redacted is not None
        else report.get("reproducibility_score_C")
    )
    ranked_score_f = _report_float(ranked_score)
    fully_rankable = (
        "paper_id" in report
        and "verdict" in report
        and ranked_score_f is not None
        and 0.0 <= ranked_score_f <= 1.0
    )
    if fully_rankable:
        report["report_schema"] = REPORT_SCHEMA
        report["ranked_provenance"] = True
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _report_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if out == out and abs(out) != float("inf") else None


def _format_score(value: float | None) -> str:
    return "NA" if value is None else f"{value:.3f}"


def _rankable_score(path: Path, field: str, raw: object) -> float | None:
    """A reproducibility score for the rank view: ``None`` when the field is
    absent or JSON null (an unrun arm — arm_report emits ``None`` for that), else
    a finite value in ``[0, 1]``. A present, non-null but non-finite or
    out-of-range value is a corrupt or tampered report -> fail closed (Codex
    round-7 [high]: reject out-of-range ranked scores; the score is in ``[0, 1]``
    by construction, so anything outside it did not come from the harness)."""
    if raw is None:
        return None
    value = _report_float(raw)
    if value is None or not 0.0 <= value <= 1.0:
        raise SystemExit(
            f"{path}: {field}={raw!r} is not a reproducibility score in [0, 1]"
        )
    return value


def _rank_cmd(args: argparse.Namespace) -> int:
    rows: list[_RankRow] = []
    for raw_path in args.reports:
        path = Path(raw_path)
        data = _load_json(path)
        if not isinstance(data, dict):
            raise SystemExit(f"report is not an object: {path}")
        # Round-7 [high]: only a report emitted by `report` over a PROVENANCED
        # synth C-arm carries this typed attestation. Require it before trusting
        # ANY report-level metadata, so a stale pre-provenance report or an edited
        # file (right-looking fields but no proven C-arm behind them) cannot rank.
        if (
            data.get("report_schema") != REPORT_SCHEMA
            or data.get("ranked_provenance") is not True
        ):
            raise SystemExit(
                f"{path}: not a rankable benchmark report — missing the "
                f"{REPORT_SCHEMA!r} ranked-provenance attestation that `report` "
                "stamps only for a provenanced synth C-arm"
            )
        paper_id = _clean_paper_id(data.get("paper_id"))
        if paper_id is None:
            raise SystemExit(f"{path}: report is missing a real paper_id")
        verdict = data.get("verdict")
        if not isinstance(verdict, str) or verdict not in VERDICT_INDEX:
            raise SystemExit(f"{path}: report is missing a 4-way verdict")
        score_cr = _rankable_score(
            path,
            "reproducibility_score_C_redacted",
            data.get("reproducibility_score_C_redacted"),
        )
        score_c = _rankable_score(
            path, "reproducibility_score_C", data.get("reproducibility_score_C")
        )
        leak = _report_float(data.get("leak_c_graded"))
        sort_score = score_cr if score_cr is not None else score_c
        if sort_score is None:
            raise SystemExit(
                f"{path}: report carries no rankable reproducibility score "
                "(both reproducibility_score_C and _C_redacted are absent)"
            )
        flags: list[str] = []
        if leak is not None and leak >= LEAK_GRADED_THRESHOLD:
            flags.append("leak")
        if score_cr is None:
            flags.append("unverified")
        if verdict in FLAWED_VERDICTS:
            flags.append("flawed")
        rows.append(
            _RankRow(
                paper_id=paper_id,
                verdict=verdict,
                score_c_redacted=score_cr,
                score_c=score_c,
                leak_c_graded=leak,
                flags=tuple(flags),
                sort_score=sort_score,
            )
        )

    # Verdict-grouped DIAGNOSTIC ranking (NOT a flat global leaderboard): rows
    # are grouped by the 4-way verdict, and within a group ordered by
    # verified-first, then graded score, then leak-clean, then paper_id. The
    # grouping keeps a wrong-but-close run from outranking a correct
    # faithful-to-flawed one across verdicts (Codex round 1); the verified and
    # leak-clean tiers are IN the sort key, not just labels, so an answer-visible
    # or leaky row cannot outrank cleaner evidence within its group (round 2).
    rows.sort(
        key=lambda r: (
            VERDICT_INDEX[r.verdict],
            0 if r.score_c_redacted is not None else 1,  # verified first
            -r.sort_score,
            1 if "leak" in r.flags else 0,  # leak-clean first
            r.paper_id,
        )
    )
    sys.stdout.write(
        "paper_id | verdict | score_C_redacted | score_C | leak_c_graded | flags\n"
    )
    for row in rows:
        sys.stdout.write(
            f"{row.paper_id} | {row.verdict} | "
            f"{_format_score(row.score_c_redacted)} | {_format_score(row.score_c)} | "
            f"{_format_score(row.leak_c_graded)} | {','.join(row.flags)}\n"
        )
    return 0


def _detect_method_class_cmd(args: argparse.Namespace) -> int:
    """ADVISORY (M4): propose deterministic|stochastic from the paper text.

    The proposal is printed for a human to review and write into oracle.json;
    the run path never consumes it — ``_method_class`` keeps requiring an
    explicit declaration, and an explicit value is never overridden."""
    from .method_class import detect_method_class, detection_dict, read_paper_text

    paper = Path(args.paper_txt)
    try:
        text = read_paper_text(paper)
    except OSError as e:
        # Exit 2, not 1: a sweep script must be able to tell "abstained,
        # declare by hand" (exit 1, JSON on stdout) from "never read the
        # paper" (red-team P3).
        sys.stderr.write(f"cannot read paper text {paper}: {e}\n")
        return 2
    detection = detect_method_class(text)
    json.dump(detection_dict(detection), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if detection.proposal else 1


def _extract_oracle_cmd(args: argparse.Namespace) -> int:
    """HOST-side TRUSTED draft extraction (M4): the model reads the paper and
    proposes oracle cells, written as oracle.draft.json. Toolless chat, so
    --reasoning-effort is usable here (unlike synth). The draft is never
    auto-consumed: it may not be written as oracle.json, and its _draft
    marker makes the run path's loader refuse it until a human reviews and
    deletes the marker."""
    from .extract_oracle import DRAFT_NAME, extract_oracle
    from .method_class import read_paper_text
    from .model_client import ModelClient

    paper = Path(args.paper_txt)
    try:
        text = read_paper_text(paper)
    except OSError as e:
        raise SystemExit(f"cannot read paper text {paper}: {e}") from e

    out = Path(args.out) if args.out else paper.parent / DRAFT_NAME
    # casefold: on a case-insensitive filesystem (macOS APFS default) writing
    # Oracle.JSON creates the file the run path opens as oracle.json.
    if out.name.casefold() == ORACLE_NAME:
        raise SystemExit(
            f"refusing to write a draft as {ORACLE_NAME}: extract-oracle "
            "output is a DRAFT a human must review and promote"
        )

    client = ModelClient.for_backend(
        args.backend,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
    )
    result = extract_oracle(
        client,
        text,
        backend=args.backend,
        paper_id=args.paper_id,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        timeout_s=args.call_timeout,
    )
    if not result.ok or result.draft is None:
        raise SystemExit(f"extract-oracle: {result.error}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.draft, indent=2) + "\n", encoding="utf-8")
    summary = {
        "draft": str(out),
        "paper_id": result.draft["paper_id"],
        "method_class": result.draft["method_class"],
        "cells": len(result.draft["cells"]),
        "model_calls": result.model_calls,
        "warnings": result.warnings,
    }
    json.dump(summary, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _assess_cmd(args: argparse.Namespace) -> int:
    oracle = _load_oracle(args.oracle)
    _task_shape(oracle)  # same fail-closed validation as the run/synth paths
    real = _load_json(args.results)
    perturbed = _load_json(args.perturbed) if args.perturbed else []
    # A post-hoc assess of already-collected records cannot re-derive whether
    # the perturbation moved the data (the data dirs are gone), so the operator
    # asserts it when the source was a non-perturbable dataset (Codex round-16
    # review): the guard is then inconclusive, not falsely hardcode-suspect.
    a = assess(
        real,
        perturbed,
        oracle,
        perturbation_ineffective=args.perturbation_ineffective,
    )
    return _emit(
        _assessment_dict(
            a,
            extra_records=_extra_records_from_runs([real], oracle),
            paper_id=_paper_id_from_oracle(oracle),
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ara-step2", description="ARA Step-2 graphcode2results (M0)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="execute a canned module and assess it")
    run.add_argument(
        "--canned",
        required=True,
        help="fixture dir containing canned_module.py + oracle.json",
    )
    run.add_argument(
        "--data",
        required=True,
        help="data dir the module reads (staged next to it, read-only in M1+)",
    )
    run.add_argument("--work", default=None, help="work dir (default: a temp dir)")
    run.add_argument(
        "--runs",
        type=int,
        default=1,
        help="independent runs (plan A7/M3): a stochastic fixture gets one "
        "seed per run and the runs must AGREE within each cell's tolerance; "
        ">= 2 runs make the faithful-to-flawed outcome reachable",
    )
    run.add_argument("--timeout", type=float, default=600.0)
    run.add_argument(
        "--python",
        default=sys.executable,
        help="interpreter for the module (must have the module's deps)",
    )

    asr = sub.add_parser("assess", help="assess already-collected result records")
    asr.add_argument("--results", required=True, help="JSON records from the real run")
    asr.add_argument(
        "--perturbed", default=None, help="JSON records from the perturbed run"
    )
    asr.add_argument("--oracle", required=True, help="oracle.json path")
    asr.add_argument(
        "--perturbation-ineffective",
        action="store_true",
        help="assert the perturbation could not move the source data (a "
        "non-CSV/non-numeric dataset): the anti-hardcode guard is marked "
        "INCONCLUSIVE rather than hardcode-suspect (fail-closed)",
    )

    syn = sub.add_parser(
        "synth", help="live: synthesize a module with a model, sandbox-run, assess"
    )
    syn.add_argument("--fixture", required=True, help="oracle fixture dir")
    syn.add_argument(
        "--arm",
        choices=("A", "B", "C", "D", "E"),
        default="A",
        help="input arm (plan A6 + ADR-0010): A = paper + scaffold + profile, "
        "B = scaffold-only, C = paper-only, D = profile-only (projected), "
        "E = paper + projected profile; each arm accepts exactly its own "
        "input flags",
    )
    syn.add_argument(
        "--paper-txt", default=None, help="extracted paper text (arms A, C, E)"
    )
    syn.add_argument(
        "--scaffold", default=None, help="Step-1 stub scaffold .py (arms A and B)"
    )
    syn.add_argument(
        "--profile",
        default=None,
        help="Step-1 profile.json (arms A, D, E; D/E stage it PROJECTED per "
        "ADR-0010 — paper-free arm B refuses it, since a raw profile names "
        "the paper)",
    )
    syn.add_argument("--data", required=True, help="code-free data dir to stage")
    syn.add_argument(
        "--redact",
        action="store_true",
        help="paper-REDACTED arm (plan A5ii): scrub the oracle's reported values "
        "from every staged text surface (paper, scaffold, profile, task, "
        "sidecars); staging fails closed if any value survives",
    )
    syn.add_argument(
        "--allow-data-value",
        action="append",
        default=[],
        metavar="VALUE@GLOB",
        help="reported magnitude plus data-relative relpath glob the fixture "
        "certifies as a legitimate raw-data coincidence, e.g. "
        "'89.0@Fashion-MNIST.csv'; '*', '?', and character classes do not "
        "cross '/', while a '**' segment matches recursively; repeatable; only "
        "valid with --redact",
    )
    syn.add_argument("--work", default=None, help="work dir (default: a temp dir)")
    syn.add_argument(
        "--runs",
        type=int,
        default=1,
        help="independent scored runs of the synthesized module (plan A7/M3); "
        "a stochastic fixture gets one seed per run",
    )
    syn.add_argument("--backend", choices=("local", "frontier", "cloud"), required=True)
    syn.add_argument("--base-url", required=True, help="model endpoint base URL")
    syn.add_argument("--model", required=True, help="model id to request")
    syn.add_argument(
        "--api-key-env",
        default=None,
        help="env var holding the API key (required for frontier)",
    )
    syn.add_argument("--image", default="ara-step2-exec", help="execution image tag")
    syn.add_argument(
        "--build-image",
        action="store_true",
        help="docker-build the execution image from the fixture's lock first",
    )
    syn.add_argument("--max-calls", type=int, default=40)
    syn.add_argument("--max-repairs", type=int, default=3)
    syn.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORT_CHOICES,
        default=None,
        help="GPT-5/o-series reasoning effort. For frontier synth with function "
        "tools this is routed through the Responses API; pass 'none' to omit "
        "the request field.",
    )
    syn.add_argument(
        "--read-chunk-bytes",
        type=int,
        default=48_000,
        help="bytes returned by each read_file call (default: 48000). Small "
        "values (4096-8192) are recommended for local backends with <=131072 "
        "context because CSV tokenizes at roughly 1 token/byte.",
    )
    syn.add_argument(
        "--max-tokens",
        type=int,
        default=16_384,
        help="max output/completion tokens per call (raise for reasoning models, "
        "whose reasoning tokens count against it)",
    )
    syn.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature, a pinned artifact-recorded treatment "
        "(omitted = 0.2, the panel standard). Some vendors enforce a value: "
        "Moonshot-served kimi-k3 rejects anything but 1.0. Explicit values "
        "are refused on routes that omit temperature (frontier Responses / "
        "reasoning-model payloads) instead of being silently dropped.",
    )
    syn.add_argument(
        "--price-in-per-mtok",
        type=float,
        default=None,
        help="USD per 1M input tokens for cost accounting in reports; local "
        "serving is typically 0",
    )
    syn.add_argument(
        "--price-out-per-mtok",
        type=float,
        default=None,
        help="USD per 1M output tokens for cost accounting in reports; local "
        "serving is typically 0",
    )
    syn.add_argument(
        "--one-shot",
        action="store_true",
        help="no run_module tool: the first written module is final",
    )
    syn.add_argument(
        "--timeout", type=float, default=1800.0, help="sandboxed run timeout (s)"
    )
    syn.add_argument(
        "--call-timeout", type=float, default=900.0, help="per model call timeout (s)"
    )
    syn.add_argument("--memory", default="8g", help="container memory limit")
    syn.add_argument("--cpus", default="4", help="container cpu limit")

    det = sub.add_parser(
        "detect-method-class",
        help="ADVISORY: propose deterministic|stochastic from vocabulary "
        "evidence in the paper text (exit 0 = proposal, 1 = abstained, "
        "2 = unreadable paper); a human writes the class into oracle.json — "
        "the run path never consumes the proposal",
    )
    det.add_argument("--paper-txt", required=True, help="extracted paper text")

    ext = sub.add_parser(
        "extract-oracle",
        help="HOST-side trusted step: model-extract a DRAFT oracle "
        "(oracle.draft.json) from the paper text; never auto-consumed — a "
        "human reviews, deletes the _draft marker, and saves as oracle.json",
    )
    ext.add_argument("--paper-txt", required=True, help="extracted paper text")
    ext.add_argument(
        "--paper-id",
        default=None,
        help="expected paper id (arXiv/DOI); wins over the model's extraction",
    )
    ext.add_argument(
        "--out",
        default=None,
        help="draft path (default: oracle.draft.json next to the paper text); "
        "may never be named oracle.json",
    )
    ext.add_argument(
        "--backend", choices=("local", "frontier", "cloud"), default="frontier"
    )
    ext.add_argument("--base-url", required=True, help="model endpoint base URL")
    ext.add_argument("--model", required=True, help="model id to request")
    ext.add_argument(
        "--api-key-env",
        default=None,
        help="env var holding the API key (required for frontier)",
    )
    ext.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORT_CHOICES,
        default=None,
        help="GPT-5/o-series reasoning effort. Extract-oracle is toolless and "
        "uses Chat Completions; synth+frontier uses Responses when function "
        "tools are present. Pass 'none' to omit the request field.",
    )
    ext.add_argument("--max-tokens", type=int, default=16_384)
    ext.add_argument(
        "--call-timeout", type=float, default=600.0, help="per model call timeout (s)"
    )

    rep = sub.add_parser(
        "report",
        help="combine per-arm assessment.json files into the A6 report "
        "(scaffold_value / graph_loss / leak)",
    )
    rep.add_argument("--arm-a", default=None, help="arm-A (intact) assessment.json")
    rep.add_argument("--arm-b", default=None, help="arm-B assessment.json")
    rep.add_argument("--arm-c", default=None, help="arm-C assessment.json")
    rep.add_argument("--arm-d", default=None, help="arm-D assessment.json")
    rep.add_argument("--arm-e", default=None, help="arm-E assessment.json")
    rep.add_argument(
        "--arm-a-redacted", default=None, help="arm-A REDACTED assessment.json"
    )
    rep.add_argument(
        "--arm-c-redacted", default=None, help="arm-C REDACTED assessment.json"
    )
    rep.add_argument(
        "--arm-d-redacted", default=None, help="arm-D REDACTED assessment.json"
    )
    rep.add_argument(
        "--arm-e-redacted", default=None, help="arm-E REDACTED assessment.json"
    )
    rep.add_argument(
        "--paper-id",
        default=None,
        help="paper id to copy into the report JSON (otherwise inferred from "
        "assessment.json when present)",
    )
    rep.add_argument(
        "--verdict",
        choices=VERDICT_ORDER,
        default=None,
        help="4-way verdict to copy into the report JSON (otherwise inferred "
        "from C_redacted, C, A_redacted, A, then B)",
    )

    rank = sub.add_parser(
        "rank",
        aliases=["benchmark"],
        help="rank ARA Step-2 report JSONs by leak-aware graded reproducibility",
    )
    rank.add_argument("reports", nargs="+", help="report JSON path(s)")

    from .replicate import add_parser as add_replicate_parser

    add_replicate_parser(sub)

    args = parser.parse_args(argv)
    if (
        hasattr(args, "reasoning_effort")
        and args.reasoning_effort == "none"
        and getattr(args, "backend", None) != "cloud"
    ):
        # OpenAI has no literal "none": omission is the off-switch there. The
        # cloud (Ollama-style) vocabulary DOES have "none" and it genuinely
        # disables thinking, while omission runs the serve default - so for
        # cloud the literal value must survive (a normalized eff-none lane
        # would silently duplicate the default lane).
        args.reasoning_effort = None
    if args.command == "run":
        return _run_canned(args)
    if args.command == "assess":
        return _assess_cmd(args)
    if args.command == "synth":
        return _synth_cmd(args)
    if args.command == "detect-method-class":
        return _detect_method_class_cmd(args)
    if args.command == "extract-oracle":
        return _extract_oracle_cmd(args)
    if args.command == "report":
        return _report_cmd(args)
    if args.command in ("rank", "benchmark"):
        return _rank_cmd(args)
    if args.command == "replicate":
        from .replicate import main as replicate_main

        return replicate_main(args)
    parser.error(f"unknown command: {args.command}")  # pragma: no cover
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
