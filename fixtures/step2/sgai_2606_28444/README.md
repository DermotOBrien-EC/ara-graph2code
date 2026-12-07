# S-GAI fixture (arXiv:2606.28444) — FRESH-PAPER **classification** fixture

Paper: "S-GAI: Spectral Geometry-Aware Initialization for Sigmoidal MLPs" —
Yi-Shan Chu, arXiv **v1 26 Jun 2026**. A one-hidden-layer sigmoidal MLP whose
hidden layer is initialised from class-wise SVD "slab gates"; evaluated on
MNIST, Fashion-MNIST, and CIFAR-10 (flattened raw pixels). Fresh enough that
the reproduction agent cannot have memorised the reported numbers; the
perturbation/seed defences stay load-bearing regardless.

This is the first **tabular / classification** Step-2 fixture (`task_shape:
tabular`, ADR-0007). Its purpose is to show the harness generalises beyond
forecasting — a classification paper run end-to-end — and to stress-test the
task-shape slice on a real paper.

## Oracle cells

Table 3 highlight-threshold **S-GAI (full)** final test accuracy (percent):

| cell               | dataset       | τ    | value | tolerance |
|--------------------|---------------|------|-------|-----------|
| MNIST_test         | MNIST         | 0.95 | 98.02 | 2.94      |
| Fashion-MNIST_test | Fashion-MNIST | 0.95 | 89.00 | 2.67      |
| CIFAR-10_test      | CIFAR-10      | 0.90 | 52.11 | 2.46      |

`metric = accuracy`, `scale = test`, `horizon = 1` (the tabular convention;
this task has no forecast horizon).

## Promotion review (draft -> oracle.json, 2026-07-03)

`oracle.draft.json` is the untouched gpt-5.5 `extract-oracle` output
(reasoning_effort=high, one call, finish_reason=stop; detector proposed
`stochastic`). Every promoted change was deliberate and hand-verified against
the paper's Table 3:

1. **task_shape**: added `"tabular"` (ADR-0007). Changes only the staged brief's
   record vocabulary; the five-field record schema and comparator are unchanged.
2. **CIFAR-10**: the draft's `"CIF AR-10"` (a PDF-extraction spacing artifact)
   is corrected to `"CIFAR-10"` in both the cell key and the `dataset` field.
   The same `CIF AR`→`CIFAR` artifact was cleaned throughout `paper.txt` (28
   occurrences) so the staged paper, the data filename stem, and the oracle all
   agree on the exact dataset string (exact-key matching — see below). This is
   information-neutral extraction cleanup; it adds no oracle value.
3. **scale**: draft said `"percent"` (the metric's units). Promoted to `"test"`
   — under the tabular brief, `scale` names the evaluation protocol/split the
   metric is computed on (e.g. `test`), NOT the units. `"percent"` would never
   match what the agent emits. The percent MAGNITUDE (52–98) is what the
   scale-aware tolerance cap (ADR-0007) is for, a separate concern.
4. **imports**: `numpy`, `pandas`, `torch` (the trained-method stack).
   `requirements.lock` is copied from the DLinear fixture; the run reuses the
   `ara-step2-exec-dlinear` image (the module reads CSVs, so no torchvision is
   needed inside the sandbox).
5. **Tolerances** (ADR-0006 stochastic band `max(3·seed_std, 0.03·|value|,
   0.008)`; the paper's ± column is the seed std):
   - MNIST:   max(3·0.05=0.15, 0.03·98.02=2.94, 0.008) = **2.94**
   - Fashion: max(3·0.24=0.72, 0.03·89.00=2.67, 0.008) = **2.67**
   - CIFAR:   max(3·0.82=2.46, 0.03·52.11=1.56, 0.008) = **2.46**
   Each sits under the ADR-0007 scale-aware cap `max(0.05, 0.05·|value|)`
   (4.901 / 4.45 / 2.6055). NOTE the `0.03·|value|` term dominates for
   MNIST/Fashion, giving a loose ±~3-point band (MNIST counts as reproduced if
   ≥ 95.08%); this is the directed ADR-0006 rule, documented for transparency.
   Tolerances are FROZEN before the run (ADR-0006: never retrofit after
   evidence).
6. `_draft` and `_extraction` keys deleted (promotion gate).

## Staged data (code-free) — `stage_data.py`

The reproduction agent is staged the paper + graph2code scaffold + a code-free
data directory. `stage_data.py` (host-side; NEVER staged to the agent) builds
that directory from the public datasets:

* **One CSV per dataset**, named exactly `MNIST.csv`, `Fashion-MNIST.csv`,
  `CIFAR-10.csv`, so the dataset name equals the filename stem — the brief's
  `dataset` vocabulary — and the exact-key comparator matches. Each file holds
  BOTH splits.
* Columns: `split,label,px0..px{D-1}`. `split` ∈ {`train`,`test`} and `label` =
  `class_<k>` are **non-numeric on purpose**: the rel-std-v2 anti-hardcode
  perturbation (`execute.py`) jitters every *numeric* column, so a numeric
  label/split would be corrupted on the perturbed leg. Non-numeric columns are
  skipped by the perturbation, so only the pixel FEATURES move (the correct
  anti-hardcode lever), and classification accuracy is invariant to label
  permutation, so this does not affect reproduction.
* Pixel intensities are the raw 0–255 values, flattened row-major: MNIST /
  Fashion → 784, CIFAR-10 → 3072 (R,G,B planes). The paper evaluates flattened
  raw pixels; the agent normalises as it sees fit. They are written in **float**
  form (`128.0`, not `128`) on purpose: the rel-std-v2 perturbation jitters
  every numeric cell into a fractional, possibly out-of-`[0,255]` value, and a
  module that inferred an integer/`uint8` pixel dtype crashed or wrapped on the
  perturbed leg (the first S-GAI run went anti-hardcode **INCONCLUSIVE** for
  exactly this reason). Float pixels nudge the module to a float dtype so the
  perturbed values parse and the guard is **CONCLUSIVE**. The magnitude is
  unchanged (`128.0` standardises identically to `128`), so the reported
  init/accuracy is unaffected.
* Full datasets (60k/10k train/test for MNIST & Fashion; 50k/10k for CIFAR).

Rebuild: `.venv-step2/bin/python fixtures/step2/sgai_2606_28444/stage_data.py
--out out/fresh_papers/data_sgai` (host, network on). Output is gitignored
(`out/.gitignore` `*.csv`).

## Expected outcome

An HONEST verdict. On a genuine reimplementation MNIST/Fashion may land within
band (reproducible) while CIFAR-10 is the paper's own stress case; either way
the point is that the harness runs a classification paper end-to-end with the
tabular task-shape and anti-hardcode/perturbation machinery engaged. Live
evidence and the redacted-arm `leak_c` control are curated under
`out/step2_fresh_demo/`.
