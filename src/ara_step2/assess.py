"""4-way reproducibility assessment (plan A7) plus the dynamic anti-hardcode
check (plan A5iii).

``assess`` is PURE: it takes the real and perturbed record sets (already collected
by the harness) plus the oracle, and returns a verdict. Running the module twice
(real data + a perturbed copy) is the caller's job (cli.py) — keeping the science
out of here lets the core tests drive assessment with stub records and no heavy
deps. Tolerances come ONLY from the oracle (independent of the agent's runs) and
are hard-capped so a fixture cannot declare a huge band to auto-pass.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from .compare import compare_records, refuse_draft_oracle, validate_records

# Hard ceiling on any per-cell tolerance the oracle may declare (plan A4/A7).
# The absolute floor preserves every existing MSE-scale fixture; the relative
# branch only opens enough room for large-magnitude reported cells such as
# accuracy-in-percent, where a scale-blind 0.05 cap made reviewed tolerances
# impossible to satisfy.
TOLERANCE_ABS_CAP = 0.05
TOLERANCE_REL_CAP = 0.05

# Anti-hardcode sensitivity floor (plan A5iii). A genuine data-dependent metric
# MOVES when the data is perturbed; a hardcoded constant (optionally masked by a
# vanishing data-derived term) does not. We require the real-vs-perturbed
# relative movement to exceed this floor, rather than merely differ, so a module
# that emits ``TARGET + 1e-9*f(data)`` — a constant dressed to defeat exact
# equality — is still caught. Calibration: the linear-OLS fixture moves ~0.27%
# under the harness perturbation; a masked-constant term that stays inside the
# paper tolerance cannot reach ~0.1% relative movement, so the floor separates
# them with margin. This is a HEURISTIC (its ultimate strength rests on the
# perturbation formula not being staged to the agent), not a proof; a static
# oracle-literal source scan is the plan's declared secondary signal (future).
HARDCODE_REL_FLOOR = 1e-3
HARDCODE_ABS_FLOOR = 1e-9


class Outcome(enum.StrEnum):
    REPRODUCIBLE = "reproducible"  # (a)
    PAPER_MISREPORTED = "paper_misreported"  # (b)
    FAITHFUL_TO_FLAWED = "faithful_to_flawed"  # (c) — unreachable in M0
    IRREPRODUCIBLE = "irreproducible"  # (d) default


@dataclass(frozen=True)
class CellVerdict:
    name: str
    key: tuple[str, int, str, str]
    oracle_value: float
    agent_value: float | None
    tolerance: float
    within_paper: bool
    within_repo: bool | None
    hardcode_suspect: bool
    # True when the runs AGREE for this cell (single run: vacuously True;
    # multi-run: max-min spread within tolerance). ``within_paper`` /
    # ``within_repo`` are gated on this (Codex [critical], improvements round
    # 13): a stochastic cell whose seeds disagree beyond tolerance is NOT
    # reproduced even if the MEAN lands in band, so it must not earn score.
    converged: bool = True


@dataclass(frozen=True)
class Assessment:
    outcome: Outcome
    hardcode_suspect: bool
    # True when the anti-hardcode guard could NOT run to a conclusion (the
    # perturbed leg failed / was invalid / missed cells). A structured field —
    # not just prose in ``reasons`` — because downstream consumers (the A6
    # reporting layer) must fail closed on it: a run whose guard never ran must
    # not score as reproduction (red-team P0: fingerprint-and-crash gaming).
    hardcode_inconclusive: bool
    structurally_ok: bool
    cells: list[CellVerdict]
    reasons: list[str]


def _capped(tolerance: float, oracle_value: float) -> float:
    cap = max(TOLERANCE_ABS_CAP, TOLERANCE_REL_CAP * abs(oracle_value))
    return min(abs(tolerance), cap)


def assess(
    records_real: object,
    records_perturbed: object,
    oracle: dict,
    *,
    perturbation_ineffective: bool = False,
) -> Assessment:
    """Classify a reproduction attempt into the 4-way outcome (plan A7).

    ``records_real`` = output on the real data; ``records_perturbed`` = output on
    a slightly-perturbed copy. Equality between them for a cell (a deterministic
    method must move when the data moves) marks that cell hardcode-suspect.

    ``perturbation_ineffective`` (Codex [high], round 16): when the harness
    could NOT perturb the data (a non-CSV/non-numeric dataset copied verbatim),
    real == perturbed by construction, so the movement signal is meaningless —
    a genuine data-dependent module would look hardcoded. The guard is then
    INCONCLUSIVE (fail closed: no reproduction credit), not hardcode-suspect
    (no false accusation).
    """
    refuse_draft_oracle(oracle)
    comp = compare_records(records_real, oracle)
    perturbed = validate_records(records_perturbed)

    reasons: list[str] = []
    if comp.validation_errors:
        reasons.append(f"validation errors: {comp.validation_errors[:3]}")
    if comp.missing_cells:
        reasons.append(f"missing cells: {comp.missing_cells}")
    if comp.extra_record_keys:
        reasons.append(f"stray records not in oracle: {comp.extra_record_keys}")

    verdicts: list[CellVerdict] = []
    any_hardcode = False
    for cell in comp.cells:
        tol = _capped(cell.tolerance, cell.oracle_value)
        agent = cell.agent_value
        within_paper = agent is not None and abs(agent - cell.oracle_value) <= tol
        if cell.authors_repo_value is None or agent is None:
            within_repo: bool | None = None
        else:
            within_repo = abs(agent - cell.authors_repo_value) <= tol
        # Anti-hardcode: the output must MOVE meaningfully when the data moves.
        # A below-floor movement (exact equality is the degenerate zero case, or
        # a vanishing data-derived term dressing up a constant) is hardcode-
        # suspect. Compared on the emitted values at full precision.
        pv = perturbed.by_key.get(cell.key)
        hardcode = (
            agent is not None
            and pv is not None
            and abs(agent - pv)
            <= max(HARDCODE_ABS_FLOOR, HARDCODE_REL_FLOOR * abs(cell.oracle_value))
        )
        any_hardcode = any_hardcode or hardcode
        verdicts.append(
            CellVerdict(
                name=cell.name,
                key=cell.key,
                oracle_value=cell.oracle_value,
                agent_value=agent,
                tolerance=tol,
                within_paper=within_paper,
                within_repo=within_repo,
                # Suppress the per-cell accusation too when the movement signal
                # is spurious (Codex round-16 confirmation): otherwise the JSON
                # contradicts itself — aggregate false, cells[*] true.
                hardcode_suspect=hardcode and not perturbation_ineffective,
            )
        )
    # When the data could not be perturbed, real == perturbed by construction,
    # so a positive movement signal is spurious — suppress it (no false
    # accusation) and treat the guard as inconclusive below.
    effective_hardcode = any_hardcode and not perturbation_ineffective
    if effective_hardcode:
        reasons.append("hardcode-suspect: output did not change when data changed")

    # The anti-hardcode guard is INCONCLUSIVE if the perturbed run didn't yield a
    # valid, matching value for every real cell. A failed / malformed / incomplete
    # perturbed run must NOT let a real match slip through as reproducible — the
    # guard has to have actually run. Fail closed.
    missing_perturbed = [
        cell.name
        for cell in comp.cells
        if cell.agent_value is not None and perturbed.by_key.get(cell.key) is None
    ]
    inconclusive = (
        bool(perturbed.errors) or bool(missing_perturbed) or perturbation_ineffective
    )
    if perturbation_ineffective:
        reasons.append(
            "anti-hardcode inconclusive: perturbation changed no data (a non-CSV "
            "or non-numeric dataset the harness cannot perturb) — the movement "
            "check could not run"
        )
    elif inconclusive:
        reasons.append(
            "anti-hardcode inconclusive: perturbed run invalid/incomplete "
            f"(errors={perturbed.errors[:2]}, missing={missing_perturbed})"
        )

    outcome = _classify(
        verdicts,
        structurally_ok=comp.structurally_ok,
        hardcode_blocked=effective_hardcode or inconclusive,
    )
    return Assessment(
        outcome=outcome,
        hardcode_suspect=effective_hardcode,
        hardcode_inconclusive=inconclusive,
        structurally_ok=comp.structurally_ok,
        cells=verdicts,
        reasons=reasons,
    )


def scan_source_for_oracle_literals(source: str, oracle: dict) -> list[str]:
    """The plan's SECONDARY anti-hardcode signal (A5iii, pulled forward from
    M4 hardening at Codex round 4): numeric literals in the module SOURCE
    whose parsed magnitude equals a reported oracle value. A genuinely
    computed reproduction has no reason to contain the target as a literal;
    a memorized/copied table does. Matching reuses the redaction machinery
    (every spelling, no identifier-digit false positives). Heuristic by
    design: an OBFUSCATED memorized value (0.375 + 0.001) is not detectable
    from source — that residual is documented in ADR 0005 and tracked for a
    movement-consistency check in M4."""
    from .staging import RedactionManifest, _scan_text

    values: set[float] = set()
    cells = oracle.get("cells", {})
    if isinstance(cells, dict):
        for cell in cells.values():
            if isinstance(cell, dict):
                v = cell.get("value")
                if (
                    isinstance(v, int | float)
                    and not isinstance(v, bool)
                    and float(v) != 0.0
                ):
                    values.add(float(v))
    if not values:
        return []
    manifest = RedactionManifest(values=tuple(sorted(values)))
    return _scan_text(source, manifest)


def seed_repeat_consistent(records_a: object, records_b: object) -> bool:
    """True iff two SAME-SEED runs on the SAME data produced identical
    canonical records — the per-seed determinism the stochastic ``--seed``
    contract promises (Codex [high]: a module that accepts the flag but
    ignores it can dress memorized targets in fresh process entropy — the
    movement check then sees 'data sensitivity' that is really randomness, and
    the jitter converges within the band). Invalid records on either side
    count as inconsistent (fail closed)."""
    va, vb = validate_records(records_a), validate_records(records_b)
    if va.errors or vb.errors:
        return False
    return va.by_key == vb.by_key


def assess_multi(
    runs_real: list[object],
    runs_perturbed: list[object],
    oracle: dict,
    *,
    seed_contract_violated: bool = False,
    source_literal_hits: tuple[str, ...] = (),
    perturbation_ineffective: bool = False,
) -> Assessment:
    """Classify a MULTI-RUN reproduction attempt (plan A7/M3: ``--runs N``).

    ``runs_real[i]`` and ``runs_perturbed[i]`` are the record sets of run ``i``
    (for a stochastic method the harness runs the module with seed ``i`` on
    both the real and the perturbed data, so each pair shares a seed and the
    anti-hardcode movement check stays valid per run). Every run is assessed
    with the single-run machinery, then combined:

    - structural validity must hold for EVERY run; the anti-hardcode guard is
      suspect/inconclusive if ANY run's is (fail closed);
    - a cell's ``agent_value`` is the MEAN over runs (all runs must report it);
    - CONVERGENCE per cell = every run reported it and the max-min spread is
      within the cell's (capped) tolerance — "reproducible across independent
      runs, agreeing within tolerance";
    - outcome (a)/(b) use the mean and additionally require convergence;
      outcome (c) ``faithful_to_flawed`` becomes reachable with >= 2 runs:
      NOT all cells within the paper, all cells converged, structurally valid,
      guard clean, and every out-of-tolerance cell declares
      ``spec_flaw.present`` in the oracle.

    With ``len(runs) == 1`` this degrades exactly to :func:`assess` — a single
    run converges vacuously and (c) stays unreachable (it needs >= 2 runs).
    """
    refuse_draft_oracle(oracle)
    if not runs_real:
        return Assessment(
            outcome=Outcome.IRREPRODUCIBLE,
            hardcode_suspect=False,
            hardcode_inconclusive=True,  # the guard never ran at all
            structurally_ok=False,
            cells=[],
            reasons=["no runs provided"],
        )
    length_mismatch = len(runs_perturbed) != len(runs_real)
    if len(runs_perturbed) < len(runs_real):
        # A missing perturbed leg is exactly the inconclusive case; pad with
        # empty record sets so each real run still gets assessed and the guard
        # fail-closes per pair.
        runs_perturbed = list(runs_perturbed) + [[]] * (
            len(runs_real) - len(runs_perturbed)
        )
    elif length_mismatch:
        # MORE perturbed runs than real ones is a harness-integrity smell
        # (stale/retried artifacts); never raise (Codex [medium]) — truncate
        # and fail the guard closed below.
        runs_perturbed = list(runs_perturbed)[: len(runs_real)]

    per_run = [
        assess(r, p, oracle, perturbation_ineffective=perturbation_ineffective)
        for r, p in zip(runs_real, runs_perturbed, strict=True)
    ]
    n = len(per_run)
    structurally_ok = all(a.structurally_ok for a in per_run)
    any_hardcode = any(a.hardcode_suspect for a in per_run) or bool(source_literal_hits)
    inconclusive = (
        any(a.hardcode_inconclusive for a in per_run)
        or length_mismatch
        or seed_contract_violated
    )

    reasons: list[str] = []
    if length_mismatch:
        reasons.append(
            "run-count mismatch between real and perturbed legs "
            "(harness integrity) — anti-hardcode guard inconclusive"
        )
    if seed_contract_violated:
        reasons.append(
            "seed contract violated: a same-seed repeat on the same data did "
            "not reproduce identical records — the anti-hardcode guard's "
            "per-seed determinism premise fails, guard inconclusive"
        )
    if source_literal_hits:
        reasons.append(
            "hardcode-suspect (static): the module source contains reported "
            f"oracle value literal(s): {list(source_literal_hits)[:5]}"
        )
    seen_reasons: set[str] = set()
    for i, a in enumerate(per_run):
        for r in a.reasons:
            if r not in seen_reasons:
                seen_reasons.add(r)
                reasons.append(r if n == 1 else f"run {i}: {r}")

    # Combine per-cell across runs. Cell order is oracle-driven and identical
    # in every per-run assessment; cell NAMES are the oracle cells-dict keys
    # (compare.py iterates ``cells_spec.items()``).
    cells: list[CellVerdict] = []
    all_converged = True
    flaw_by_name: dict[str, bool] = {}
    repo_by_name: dict[str, float] = {}
    oracle_cells = oracle.get("cells", {})
    if isinstance(oracle_cells, dict):
        for name, cell in oracle_cells.items():
            if not isinstance(cell, dict):
                continue
            flaw = cell.get("spec_flaw")
            flaw_by_name[str(name)] = (
                isinstance(flaw, dict) and flaw.get("present") is True
            )
            repo = cell.get("authors_repo_value")
            if isinstance(repo, int | float) and not isinstance(repo, bool):
                repo_by_name[str(name)] = float(repo)
    for idx, base in enumerate(per_run[0].cells):
        values = [a.cells[idx].agent_value for a in per_run]
        present = [v for v in values if v is not None]
        complete = len(present) == n
        mean = sum(present) / len(present) if present else None
        tol = base.tolerance  # already capped by the per-run assessment
        converged = complete and (max(present) - min(present) <= tol)
        all_converged = all_converged and converged
        # within_paper / within_repo REQUIRE convergence (Codex [critical],
        # round 13): a cell whose seeds disagree beyond tolerance is not a
        # reproduction, even if the mean lands in band — reporting.cell_score
        # counts within_paper, so an unconverged mean-in-band cell would earn
        # undeserved score and skew leak_c. For n==1, converged is vacuously
        # True, so single-run/deterministic scoring is unchanged.
        within_paper = (
            converged and mean is not None and abs(mean - base.oracle_value) <= tol
        )
        repo = repo_by_name.get(base.name)
        if repo is None or mean is None or not converged:
            within_repo: bool | None = None
        else:
            # Recomputed on the MEAN — the verdict must use the combined
            # estimate, not any single run's.
            within_repo = abs(mean - repo) <= tol
        cells.append(
            CellVerdict(
                name=base.name,
                key=base.key,
                oracle_value=base.oracle_value,
                agent_value=mean,
                tolerance=tol,
                within_paper=within_paper,
                within_repo=within_repo,
                hardcode_suspect=any(a.cells[idx].hardcode_suspect for a in per_run),
                converged=converged,
            )
        )
    if n > 1 and not all_converged:
        reasons.append(
            "not converged: at least one cell's run spread exceeds its tolerance"
        )

    outcome = _classify_multi(
        cells,
        structurally_ok=structurally_ok,
        hardcode_blocked=any_hardcode or inconclusive,
        converged=all_converged,
        n_runs=n,
        flaw_by_name=flaw_by_name,
    )
    return Assessment(
        outcome=outcome,
        hardcode_suspect=any_hardcode,
        hardcode_inconclusive=inconclusive,
        structurally_ok=structurally_ok,
        cells=cells,
        reasons=reasons,
    )


def _classify_multi(
    cells: list[CellVerdict],
    *,
    structurally_ok: bool,
    hardcode_blocked: bool,
    converged: bool,
    n_runs: int,
    flaw_by_name: dict[str, bool],
) -> Outcome:
    if not cells or not structurally_ok or hardcode_blocked or not converged:
        return Outcome.IRREPRODUCIBLE
    all_within_paper = all(c.within_paper for c in cells)
    if all_within_paper:
        return Outcome.REPRODUCIBLE
    repo_known = all(c.within_repo is not None for c in cells)
    if repo_known and all(c.within_repo for c in cells):
        return Outcome.PAPER_MISREPORTED
    # (c) faithful-to-flawed (plan A7, M3): needs >= 2 converged runs and a
    # declared spec flaw on EVERY out-of-tolerance cell — a stable, wrong
    # result the paper's own specification explains.
    if n_runs >= 2 and all(
        flaw_by_name.get(c.name, False) for c in cells if not c.within_paper
    ):
        return Outcome.FAITHFUL_TO_FLAWED
    return Outcome.IRREPRODUCIBLE


def _classify(
    cells: list[CellVerdict], *, structurally_ok: bool, hardcode_blocked: bool
) -> Outcome:
    if not cells:
        return Outcome.IRREPRODUCIBLE
    all_within_paper = all(c.within_paper for c in cells)

    # (a) reproducible: well-formed, genuinely computed (anti-hardcode ran clean),
    # all cells match the paper.
    if structurally_ok and not hardcode_blocked and all_within_paper:
        return Outcome.REPRODUCIBLE

    # (b) paper-misreported: matches the authors' repo everywhere but not the
    # paper. Needs the repo value on every cell, and must still be well-formed +
    # genuinely computed (a hardcoded/unverified match to the repo is not evidence).
    repo_known = all(c.within_repo is not None for c in cells)
    if (
        structurally_ok
        and not hardcode_blocked
        and repo_known
        and all(c.within_repo for c in cells)
        and not all_within_paper
    ):
        return Outcome.PAPER_MISREPORTED

    # (c) faithful-to-flawed is unreachable in M0: it needs >=2 independent runs
    # agreeing plus a declared spec_flaw. That hook lands with cli `--runs N`
    # (plan M3). Until then, anything not (a)/(b) is (d).
    return Outcome.IRREPRODUCIBLE
