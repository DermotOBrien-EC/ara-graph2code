# FreqLite fixture (arXiv:2606.01339) — FRESH-PAPER stochastic fixture

Paper: "FreqLite: A Lightweight Frequency-Decomposed Linear Model with
Adaptive Reversible Normalization for Robust Long-Term Time-Series
Forecasting" — arXiv v1 **2026-05-31**, i.e. after any plausible frontier
training cutoff at the time of the experiment (2026-07-03). Chosen so the
reproduction agent cannot have memorized the reported numbers; the honest
caveat is "postdates any plausible cutoff", not "provably outside training
data" — the perturbation/seed defenses stay load-bearing regardless.

Selection trail: `out/step2_fresh_demo/SELECTION.md` (four Codex hunts;
this was the only harness-shaped qualifier with absolute seed-std tables).

## Promotion review (draft -> oracle.json, 2026-07-03)

`oracle.draft.json` is the untouched gpt-5.5 extract-oracle output
(reasoning_effort=high, one call, finish_reason=stop, detector agreement:
stochastic, 8 families). Every promoted value was verified by hand against
the paper's Table (FreqLite = last MSE/MAE column pair; the h720 rows were
double-checked at ROW position because 0.444 also appears in another
column's h192 cell). Promotion changes, each deliberate:

1. **scale**: draft said `"train-standardized space"` (the model's own
   words); promoted to `"standardized"` — the staged brief's record
   vocabulary makes an agent emit exactly that string, and cell matching is
   exact-key.
2. **Scored subset**: draft had 20 cells over 5 datasets; promoted oracle
   scores **ETTh1 + ETTm2 (8 cells, 4 horizons each)** — the two datasets
   staged as data. Precedent: the linear/DLinear fixtures also score within
   the staged subset (A5i forbids target pre-selection on AGENT-VISIBLE
   surfaces; the oracle is host-side).
3. **Tolerances**: draft used ~2% of value; promoted bands are
   `max(0.008, 3% of value)` — the paper's 3-seed std is 0.001-0.005, and
   the DLinear fixture calibration (2.7-4.6% bands; our own reference
   reimplementation landed 0.0033 off) says implementation variance
   dominates seed variance.
4. **imports**: numpy/pandas/torch (the trained-method stack);
   requirements.lock copied from the DLinear fixture — the run reuses the
   `ara-step2-exec-dlinear` image.
5. MSE cells only (the paper also reports MAE; MSE suffices and halves the
   oracle surface).
