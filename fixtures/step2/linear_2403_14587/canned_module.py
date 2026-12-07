"""Canned reproduction module for arXiv:2403.14587 (closed-form OLS linear).

Adapted from this session's validated blind reproduction
(out/repro_linear_2403/blind_run2_reproduce_ols.py) to emit the ARA Step-2 A3
record contract instead of printing. It is a TRUSTED fixture (M0 runs it on a
plain subprocess, no sandbox); M1 replaces it with live agent synthesis in Docker.

It MUST load the real ETT data from ``./data`` (errors if absent) — proving it
computes rather than emitting constants, which the harness anti-hardcode check
also guards. Emits standardized-scale MSE for ETTh1@{96,336} and ETTm1@{96,336}.

Invocation contract (plan A9): ``python canned_module.py --out <path>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LinearRegression

DATA = Path(__file__).resolve().parent / "data"
CONTEXT = 720
CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
# (dataset, freq, horizon)
CELLS = [
    ("ETTh1", "h", 96),
    ("ETTh1", "h", 336),
    ("ETTm1", "m", 96),
    ("ETTm1", "m", 336),
]


def _load(name: str) -> np.ndarray:
    df = pd.read_csv(DATA / f"{name}.csv")
    return df[CHANNELS].to_numpy(np.float64)


def _borders(freq: str) -> list[int]:
    unit = 30 * 24 if freq == "h" else 30 * 24 * 4
    return [12 * unit, 16 * unit, 20 * unit]


def _windows(seg: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    # Channel-independent, shared weights: pool every channel's windows as rows.
    win = sliding_window_view(seg, CONTEXT + horizon, axis=0)  # (N, V, L+H)
    xs = [win[:, c, :CONTEXT] for c in range(win.shape[1])]
    ys = [win[:, c, CONTEXT:] for c in range(win.shape[1])]
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _mse(name: str, freq: str, horizon: int) -> float:
    data = _load(name)
    b2 = _borders(freq)
    b1 = [0, b2[0] - CONTEXT, b2[1] - CONTEXT]
    train, test = data[b1[0] : b2[0]], data[b1[2] : b2[2]]
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    train_z, test_z = (train - mu) / sd, (test - mu) / sd
    x_tr, y_tr = _windows(train_z, horizon)
    x_te, y_te = _windows(test_z, horizon)
    model = LinearRegression(fit_intercept=True).fit(x_tr, y_tr)
    pred = model.predict(x_te)
    return float(np.mean((pred - y_te) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not DATA.is_dir():
        raise SystemExit(f"data directory absent: {DATA}")
    records = [
        {
            "dataset": name,
            "horizon": horizon,
            "metric": "mse",
            "scale": "standardized",
            "value": _mse(name, freq, horizon),
        }
        for name, freq, horizon in CELLS
    ]
    Path(args.out).write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
