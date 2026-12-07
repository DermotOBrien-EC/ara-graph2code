"""Canned DLinear reproduction module (arXiv:2205.13504) — the M3 STOCHASTIC
fixture's trusted reference, adapted from the blind reproduction
(out/repro_dlinear_2205/) to the A3 record contract.

Contract: ``python canned_module.py --out <path> [--seed N]`` — reads CSVs from
``./data`` next to this file, trains DLinear (L=336, kernel 25, shared linear
layers, Adam) per (dataset, horizon) cell, and writes the standardized-scale
test MSE records. All stochastic choices derive from ``--seed``: same data +
same seed => identical output; different seeds move within the method's noise
band (the oracle's per-cell tolerance).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

SEQ_LEN = 336
KERNEL = 25
CELLS = (("ETTh1", 96), ("ETTh1", 336), ("ETTm1", 96))


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):  # [B, L, C]
        pad_front = (self.kernel_size - 1) // 2
        pad_end = self.kernel_size - 1 - pad_front
        front = x[:, :1, :].repeat(1, pad_front, 1)
        end = x[:, -1:, :].repeat(1, pad_end, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class DLinear(nn.Module):
    """Decomposition + two channel-shared linear heads (individual=False)."""

    def __init__(self, seq_len: int, pred_len: int, kernel_size: int = KERNEL):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):  # [B, L, C]
        trend = self.moving_avg(x)
        seasonal = x - trend
        seasonal_out = self.linear_seasonal(seasonal.permute(0, 2, 1))
        trend_out = self.linear_trend(trend.permute(0, 2, 1))
        return (seasonal_out + trend_out).permute(0, 2, 1)


def ett_borders(dataset: str, seq_len: int):
    """Standard Informer/Autoformer 12/4/4-month ETT split."""
    unit = 30 * 24 * (4 if dataset.startswith("ETTm") else 1)
    train_end, val_end, test_end = 12 * unit, 16 * unit, 20 * unit
    return [0, train_end - seq_len, val_end - seq_len], [train_end, val_end, test_end]


class WindowDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int):
        self.data = data.astype(np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, i):
        x = self.data[i : i + self.seq_len]
        y = self.data[i + self.seq_len : i + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)


def load_split(csv_path: Path, dataset: str, seq_len: int, pred_len: int):
    df = pd.read_csv(csv_path)
    cols = [c for c in df.columns if c != "date"]
    data = df[cols].values.astype(np.float64)
    border1s, border2s = ett_borders(dataset, seq_len)
    train_raw = data[border1s[0] : border2s[0]]
    mean, std = train_raw.mean(axis=0), train_raw.std(axis=0)
    scaled = (data - mean) / std
    return {
        name: WindowDataset(scaled[border1s[k] : border2s[k]], seq_len, pred_len)
        for k, name in enumerate(["train", "val", "test"])
    }


def evaluate(model, loader):
    model.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x)
            se += ((pred - y) ** 2).sum().item()
            n += y.numel()
    return se / n


def train_cell(csv_path: Path, dataset: str, pred_len: int, seed: int) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    splits = load_split(csv_path, dataset, SEQ_LEN, pred_len)
    train_loader = DataLoader(
        splits["train"], batch_size=32, shuffle=True, drop_last=True, generator=gen
    )
    val_loader = DataLoader(splits["val"], batch_size=32, shuffle=False)
    test_loader = DataLoader(splits["test"], batch_size=32, shuffle=False)

    model = DLinear(SEQ_LEN, pred_len)
    lr = 5e-3
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val, best_state, bad = float("inf"), None, 0
    for epoch in range(30):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        val_mse = evaluate(model, val_loader)
        for g in opt.param_groups:
            g["lr"] = lr * (0.5**epoch)
        if val_mse < best_val - 1e-6:
            best_val = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return evaluate(model, test_loader)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)

    data_dir = Path(__file__).resolve().parent / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory is missing: {data_dir}")
    records = []
    for dataset, horizon in CELLS:
        csv_path = data_dir / f"{dataset}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"required data file is missing: {csv_path}")
        mse = train_cell(csv_path, dataset, horizon, args.seed)
        records.append(
            {
                "dataset": dataset,
                "horizon": horizon,
                "metric": "mse",
                "scale": "standardized",
                "value": float(mse),
            }
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
