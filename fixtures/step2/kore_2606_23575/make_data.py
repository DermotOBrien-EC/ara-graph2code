"""Generate and verify the staged data for the KORE fixture (arXiv:2606.23575).

Run from the repo root with the AUTHORS' environment (fixture-side only; the
Step-2 agent never sees this script or the authors' code):

    cd out/step2_runs/kore_2606_23575/repo && \
      uv run python ../../../../fixtures/step2/kore_2606_23575/make_data.py

For each of the paper's 12 benchmarks x 5 replicate seeds it calls the
authors' own data generation (kore.experiments: `_dseed(3, _strhash(name),
seed)` -> `make_dataset(func, n_train, 3000, d, noise_frac=0.01, seed=ds)`,
MASTER_SEED = 2026) and writes ONE CSV per benchmark to
`out/step2_runs/data/kore_2606_23575/<stem>.csv` with columns
(seed, split, x1..xd, y), floats at %.17g (lossless float64 round-trip).

It then VERIFIES the staged artifact end-to-end: reloads every CSV, refits
the authors' KORE estimator per (benchmark, seed) on the reloaded arrays,
and asserts the 5-seed mean RMSE matches the paper's Table 2 cell to 5e-7
(Table 2 prints 6 decimals). This is the within_repo check: the staged data
plus the authors' pipeline reproduce the reported cells exactly.

Output: data CSVs (gitignored), plus `data_manifest.json` next to this
script (tracked) with shasums, shapes, and the verification table.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from kore.experiments import (  # noqa: E402  (authors' package, repo venv)
    BENCHMARKS, MAX_G_ADD, MAX_G_PAIR, _dseed, _smoothness_order, _strhash,
    make_dataset,
)
from kore.experiments import (
    auto_kore_intrinsic, refine_kore_additive, pred_additive, _predict, rmse,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_OUT = REPO_ROOT / "out/step2_runs/data/kore_2606_23575"
MANIFEST = Path(__file__).resolve().parent / "data_manifest.json"

TABLE2 = {
    "Nguyen-1": 0.000759, "Nguyen-4": 0.002063, "Nguyen-5": 0.000252,
    "Nguyen-7": 0.001108, "Nguyen-9 (2D add)": 0.000400,
    "Nguyen-10 (2D int)": 0.000665, "Friedman-1 (5D)": 0.009275,
    "Friedman-2 (4D)": 0.084253, "Franke (2D)": 0.004756,
    "Oscillator": 0.005638, "SparseAdd-20D": 0.003199,
    "SparsePair-10D": 0.001722,
}

STEMS = {
    "Nguyen-1": "Nguyen-1", "Nguyen-4": "Nguyen-4", "Nguyen-5": "Nguyen-5",
    "Nguyen-7": "Nguyen-7", "Nguyen-9 (2D add)": "Nguyen-9-2d-add",
    "Nguyen-10 (2D int)": "Nguyen-10-2d-int",
    "Friedman-1 (5D)": "Friedman-1-5d", "Friedman-2 (4D)": "Friedman-2-4d",
    "Franke (2D)": "Franke-2d", "Oscillator": "Oscillator",
    "SparseAdd-20D": "SparseAdd-20d", "SparsePair-10D": "SparsePair-10d",
}

N_SEEDS = 5
DEGREE = 3


def gen(eq: dict, seed: int):
    ds = _dseed(3, _strhash(eq["name"]), seed)
    X_tr, y_tr, X_te, y_te, _ = make_dataset(
        eq["func"], eq["n"], 3000, eq["d"], noise_frac=0.01, seed=ds,
        ranges=eq["ranges"])
    return X_tr, y_tr, X_te, y_te


def kore_fit_rmse(eq: dict, X_tr, y_tr, X_te, y_te) -> float:
    q = _smoothness_order(DEGREE)
    d = eq["d"]
    pairs = eq["known_pairs"] or [(j, j + 1) for j in range(0, d - 1, 2)]
    if d == 1:
        kr = refine_kore_additive(X_tr, y_tr, q=q, degree=DEGREE,
                                  max_G=MAX_G_ADD)
        kp = pred_additive(kr["model"], X_te)
    else:
        kr = auto_kore_intrinsic(X_tr, y_tr, pairs=pairs, q=q, degree=DEGREE,
                                 max_G_add=MAX_G_ADD, max_G_pair=MAX_G_PAIR)
        kp = _predict(kr, X_te)
    return float(rmse(y_te, kp))


def write_csv(path: Path, eq: dict, blocks) -> dict:
    d = eq["d"]
    cols = ["seed", "split"] + [f"x{j+1}" for j in range(d)] + ["y"]
    with path.open("w") as f:
        f.write(",".join(cols) + "\n")
        for seed, split, X, y in blocks:
            for i in range(X.shape[0]):
                xs = ",".join(f"{v:.17g}" for v in X[i])
                f.write(f"{seed},{split},{xs},{y[i]:.17g}\n")
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"sha256": h, "bytes": path.stat().st_size}


def reload_csv(path: Path, d: int):
    import csv
    per = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (int(row["seed"]), row["split"])
            per.setdefault(key, []).append(
                [float(row[f"x{j+1}"]) for j in range(d)] + [float(row["y"])])
    out = {}
    for key, rows in per.items():
        arr = np.asarray(rows, dtype=np.float64)
        out[key] = (arr[:, :d], arr[:, d])
    return out


def main() -> int:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"master_seed": 2026, "n_seeds": N_SEEDS, "degree": DEGREE,
                "noise_frac": 0.01, "n_test": 3000, "files": {},
                "verification": {}}
    ok_all = True
    for eq in BENCHMARKS:
        name, stem, d = eq["name"], STEMS[eq["name"]], eq["d"]
        blocks, direct_rmses = [], []
        for seed in range(N_SEEDS):
            X_tr, y_tr, X_te, y_te = gen(eq, seed)
            blocks.append((seed, "train", X_tr, y_tr))
            blocks.append((seed, "test", X_te, y_te))
            direct_rmses.append(kore_fit_rmse(eq, X_tr, y_tr, X_te, y_te))
        path = DATA_OUT / f"{stem}.csv"
        info = write_csv(path, eq, blocks)

        reloaded = reload_csv(path, d)
        reload_rmses = []
        for seed in range(N_SEEDS):
            X_tr, y_tr = reloaded[(seed, "train")]
            X_te, y_te = reloaded[(seed, "test")]
            reload_rmses.append(kore_fit_rmse(eq, X_tr, y_tr, X_te, y_te))

        mean_direct = float(np.mean(direct_rmses))
        mean_reload = float(np.mean(reload_rmses))
        ref = TABLE2[name]
        ok = abs(mean_reload - ref) < 5e-7 and abs(mean_direct - ref) < 5e-7
        ok_all &= ok
        manifest["files"][stem] = {**info, "d": d, "n_train": eq["n"],
                                   "rows": sum(b[2].shape[0] for b in blocks)}
        manifest["verification"][name] = {
            "table2": ref, "mean_rmse_direct": mean_direct,
            "mean_rmse_from_csv": mean_reload, "match": bool(ok)}
        print(f"{name:22} table2={ref:.6f} direct={mean_direct:.6f} "
              f"csv={mean_reload:.6f} {'MATCH' if ok else 'DIFF'}", flush=True)

    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{'ALL 12 MATCH' if ok_all else 'MISMATCH - DO NOT PROMOTE'}; "
          f"manifest -> {MANIFEST}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
