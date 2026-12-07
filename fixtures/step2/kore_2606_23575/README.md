# KORE fixture (arXiv:2606.23575) - fresh-but-easier, deterministic

Paper: "Solve for the Hyperparameter, Skip the Search: Kolmogorov-Optimal
Scaling Laws for Spline Regression" (v1 2026-06-22, freshness-verified incl.
companion-publication scan; selection rationale in
`out/step2_fresh_demo/hunts/hunt6_selection_kore.md`).

The fresh-but-easier complement to FreqLite:
deterministic for fixed data (no seed-to-seed variance), univariate/low-D
tabular (no channel-independent batching, i.e. none of the layout-trap class
the glm bimodality autopsy pinned), ~110-150 lines of numpy/sklearn.

## Cells

12 cells = the paper's Table 2 "KORE RMSE" column (the paper's own method;
the CV column is a baseline and is not an oracle cell). Each reported value
is the MEAN over 5 replicate datasets (seeds 0-4); the paper's protocol
(Table 7): 1% training noise, n_test = 3000, master seed 2026. task_shape =
tabular (horizon = 1, scale = `test`).

## Data (owner-approved synthetic-generation substitution, 2026-07-11)

The benchmark data is paper-generated synthetic; the authors' repo
(`github.com/bay-yearick-lab/kore`) commits the generator, not the samples.
Owner approved staging by regeneration ("go", 2026-07-11):
`make_data.py`, run inside the authors' repo env, calls their exact
generation (`_dseed(3, _strhash(name), seed)` -> `make_dataset(...,
noise_frac=0.01, n_test=3000)`, MASTER_SEED=2026, PCG64 - platform-stable)
and writes one CSV per benchmark (columns `seed,split,x1..xd,y`, floats at
%.17g) to `out/step2_runs/data/kore_2606_23575/` (gitignored).
`data_manifest.json` (tracked) records shasums, shapes, and verification.

## Verification (all 2026-07-11, this machine)

1. Authors' committed `results/benchmark.csv` seed-means match Table 2:
   **12/12 exact** at 6 decimals.
2. Full local re-run of their benchmark lane (`uv run python -m
   kore.experiments benchmark`, 6 s wall): all 60 rows reproduce; 57/1260
   values differ only at ~1e-9 relative (BLAS-order ULP noise in the
   higher-d fits), nothing near any tolerance.
3. Staged-data round trip (`make_data.py`): reload every CSV, refit the
   authors' KORE estimator per (benchmark, seed), 5-seed means match
   Table 2 **12/12** both direct and from-CSV. This is the `within_repo`
   reference: staged data + authors' pipeline = reported cells.
4. `find_data_coincidences` on the staged data vs the 12 oracle values:
   NONE.
5. Redaction dry-run on `paper.txt` (pdfplumber, x_tolerance=1.5, layout
   kept table columns separated): 12 spans redacted, `find_leaks` empty.
   The only multi-dot tokens are bibliography DOIs, which do not trip the
   guard.

## Oracle status

`oracle.draft.json` is extracted (gpt-5.5 high, 1 call, values 12/12 =
Table 2) and mechanically prepped (dataset keys = staged CSV stems, scale
= `test`, task_shape added; edits logged in `_extraction.post_edits`).
Tolerances follow ADR-0006's deterministic rule (1% of value; the
reported-precision floor 5e-7 never binds). `method_class` = deterministic:
the vocabulary detector is ambiguous (133 deterministic vs 19 stochastic
hits, the stochastic ones from related-work mentions), and determinism is
established empirically by verification (2)-(3).

**PROMOTED 2026-07-11** (owner reviewed the 12-cell table and said
"proceed"; `oracle.json` = draft minus markers plus imports [numpy,
pandas, scikit-learn, scipy]; guards re-validated on the promoted file).
Staging-time status, kept for the record: per the settled rule, promotion
is a human review that writes `oracle.json` after checking every value,
tolerance, method, method class, and import pin. The pre-staging checks
above used an in-memory unpromoted preview; nothing consumed the draft.

## Execution image

`ara-step2-exec-kore`, built from this fixture's `requirements.lock`
(numpy/scipy/pandas/scikit-learn, hashed, linux/py311). Registered in
`scripts/cloud_sweep.py` FIXTURES as `kore` (runs=1, deterministic
precedent).
