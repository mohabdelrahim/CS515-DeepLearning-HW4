"""
Hyper-parameter / architecture ablation sweeps for both parts.

These are OFAT ablations around the assignment-default
baseline: each knob is varied while all others are held at the baseline, every
run is recorded in the global run registry, and the results are aggregated into
comparison tables (CSV + Markdown) and grouped bar charts under
runs/<part>/_sweep/.

Tasks
-----
sweep_part1 - forecast-task ablations over: LSTM vs GRU, hidden size,
                   number of stacked layers, dropout, lookback window, optimizer.
sweep_part2 - comm-system ablations over: d_model, number of attention
                   heads, encoder depth, decoder depth.

The baseline configuration is trained once and reused for the baseline value of
every factor, so the number of runs stays small.
"""

from __future__ import annotations

import copy
import os
from typing import Dict, List

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from parameters import Params  # noqa: E402
from part1.run_part1 import prepare_data, run_regression  # noqa: E402
from part2.run_part2 import run_single_comm  # noqa: E402
from utils import PALETTE, _save, save_table  # noqa: E402


def _quiet(*_args, **_kwargs):
    pass


# --------------------------------------------------------------------------- #
# Part 1 - forecast-task ablations
# --------------------------------------------------------------------------- #
_P1_BASELINE = dict(model="lstm", hidden_size=64, num_layers=2, dropout=0.2,
                    lookback=20, optimizer="adamw")
_P1_FACTORS = {
    "model": ["lstm", "gru"],
    "hidden_size": [32, 64, 128],
    "num_layers": [1, 2, 3],
    "dropout": [0.0, 0.2, 0.5],
    "lookback": [10, 20, 40],
    "optimizer": ["adam", "adamw"],
}


def _p1_apply(base: Params, overrides: Dict) -> Params:
    p = copy.deepcopy(base)
    for k, v in _P1_BASELINE.items():
        setattr(p, k, v)
    for k, v in overrides.items():
        setattr(p, k, v)
    return p


def _p1_winkey(p: Params):
    # only the factors that change the windows force a data rebuild
    return (p.lookback, p.normalize, p.rolling_window, p.rolling_weights,
            round(p.gamma, 4), tuple(p.tickers), p.horizon)


def _p1_row(summary: Dict, p: Params, factor: str, value) -> Dict:
    return {
        "factor": factor, "value": value, "model": p.model,
        "hidden_size": p.hidden_size, "num_layers": p.num_layers,
        "dropout": p.dropout, "lookback": p.lookback, "optimizer": p.optimizer,
        "params": summary["params_total"], "best_val_mse": summary["best_val_mse"],
        "test_mse": summary["test_mse"], "test_rmse": summary["test_rmse"],
        "test_diracc": summary["test_diracc"],
    }


def _p1_run(base: Params, overrides: Dict, cache: Dict) -> Dict:
    p = _p1_apply(base, overrides)
    key = _p1_winkey(p)
    if key not in cache:
        cache[key] = prepare_data(p, logger=_quiet)
    windows = cache[key]
    factor = next(iter(overrides)) if overrides else "baseline"
    value = overrides.get(factor, "-")
    tag = f"forecast_{factor}-{value}"
    summary, _ = run_regression(p, windows, "forecast", p.model, tag)
    return _p1_row(summary, p, factor, value)


def run_part1_sweep(params: Params) -> None:
    out_dir = os.path.join(params.runs_dir, "part1", "_sweep")
    os.makedirs(out_dir, exist_ok=True)
    cache: Dict = {}

    base_row = _p1_run(params, {}, cache)  # baseline trained once
    rows: List[Dict] = []
    for factor, values in _P1_FACTORS.items():
        for v in values:
            if v == _P1_BASELINE[factor]:
                r = dict(base_row)
                r["factor"], r["value"] = factor, v
                rows.append(r)
            else:
                rows.append(_p1_run(params, {factor: v}, cache))

    df = pd.DataFrame(rows)
    save_table(df, os.path.join(out_dir, "part1_forecast_ablation.csv"))
    _ofat_bars(df, _P1_FACTORS, "test_rmse", "test RMSE",
               "Part 1 forecast ablations (lower is better)",
               os.path.join(out_dir, "part1_forecast_ablation.png"))
    print(f"\nPart 1 sweep tables + plot written to {out_dir}")


# --------------------------------------------------------------------------- #
# Part 2 - communication-system architecture ablations
# --------------------------------------------------------------------------- #
_P2_BASELINE = dict(d_model=64, n_head=4, enc_layers=2, dec_layers=3)
_P2_FACTORS = {
    "d_model": [32, 64, 128],
    "n_head": [2, 4, 8],
    "enc_layers": [1, 2, 3],
    "dec_layers": [2, 3, 4],
}


def _p2_apply(base: Params, overrides: Dict) -> Params:
    p = copy.deepcopy(base)
    for k, v in _P2_BASELINE.items():
        setattr(p, k, v)
    for k, v in overrides.items():
        setattr(p, k, v)
    return p


def _p2_run(base: Params, overrides: Dict) -> Dict:
    p = _p2_apply(base, overrides)
    factor = next(iter(overrides)) if overrides else "baseline"
    value = overrides.get(factor, "-")
    tag = f"sweep_{factor}-{value}"
    summary, _, sweep_df = run_single_comm(
        p, use_feedback=True, rounds=p.rounds, tag=tag, task="comm", do_sweep=True
    )
    row = {
        "factor": factor, "value": value, "d_model": p.d_model, "n_head": p.n_head,
        "enc_layers": p.enc_layers, "dec_layers": p.dec_layers,
        "params": summary["params_total"], "bler_0dB": summary["train_snr_bler"],
    }
    for snr in (4.0, 6.0):
        m = sweep_df[np.isclose(sweep_df["snr_db"], snr)] if not sweep_df.empty else []
        row[f"bler_{int(snr)}dB"] = float(m["bler"].iloc[0]) if len(m) else float("nan")
    return row


def run_part2_sweep(params: Params) -> None:
    out_dir = os.path.join(params.runs_dir, "part2", "_sweep")
    os.makedirs(out_dir, exist_ok=True)

    base_row = _p2_run(params, {})  # baseline trained once
    rows: List[Dict] = []
    for factor, values in _P2_FACTORS.items():
        for v in values:
            if v == _P2_BASELINE[factor]:
                r = dict(base_row)
                r["factor"], r["value"] = factor, v
                rows.append(r)
            else:
                rows.append(_p2_run(params, {factor: v}))

    df = pd.DataFrame(rows)
    save_table(df, os.path.join(out_dir, "part2_arch_ablation.csv"))
    _ofat_bars(df, _P2_FACTORS, "bler_4dB", "BLER @ +4 dB",
               "Part 2 architecture ablations (lower is better)",
               os.path.join(out_dir, "part2_arch_ablation.png"))
    print(f"\nPart 2 sweep tables + plot written to {out_dir}")


# --------------------------------------------------------------------------- #
# Shared plotting
# --------------------------------------------------------------------------- #
def _ofat_bars(df: pd.DataFrame, factors: Dict, metric: str, ylabel: str,
               suptitle: str, path: str) -> None:
    n = len(factors)
    ncol = 3 if n > 2 else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for ax, (factor, values) in zip(axes, factors.items()):
        sub = df[df["factor"] == factor].set_index("value").reindex(values).reset_index()
        ax.bar([str(v) for v in sub["value"]], sub[metric], color=PALETTE[0])
        ax.set_title(f"{ylabel} vs {factor}")
        ax.set_xlabel(factor)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
    for ax in axes[len(factors):]:
        ax.axis("off")
    fig.suptitle(suptitle, fontweight="bold")
    _save(fig, path)
