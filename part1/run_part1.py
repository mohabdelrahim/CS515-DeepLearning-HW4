"""
Part 1 orchestration.

Exposes run_part1(params) which dispatches on params.task:

* forecast - train the requested model on the d-day return targets (b);
* rolling  - train on the weighted rolling-average targets (c);
* turning  - train the bi-directional buy/pass detector (d);
* all_part1-- run LSTM and GRU for (b) and (c), the bi-directional detector
  for (d), then build cross-model comparison tables and a dedicated (b)-vs-(c)
  training-stability analysis (target variance, val-loss roughness, test MSE).

Every individual experiment gets its own tracked run directory; all_part1
additionally writes a summary directory with comparison tables and plots.
"""

from __future__ import annotations

import copy
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from experiment import ExperimentTracker
from parameters import Params
from part1.data import (
    StockWindowDataset,
    build_windows,
    load_prices,
    rolling_weights,
    summarize_split,
)
from part1.evaluate import evaluate_classifier, evaluate_regressor
from part1.models import build_part1_model
from part1.train import train_classifier, train_regressor
from utils import (
    PALETTE,
    _save,
    compute_macs_flops,
    count_parameters,
    get_device,
    human_count,
    plot_training_curves,
    save_table,
    set_seed,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# --------------------------------------------------------------------------- #
# Data preparation (shared by every Part 1 task)
# --------------------------------------------------------------------------- #
def prepare_data(params: Params, logger=print):
    logger("Loading price data ...")
    frames = load_prices(
        params.tickers, params.start, params.end, params.data_dir,
        synthetic=params.synthetic, cache=params.cache, seed=params.seed, logger=logger,
    )
    logger("Building leakage-safe sliding windows ...")
    windows, feat_names, feat_stats = build_windows(
        frames, params.tickers, params.lookback, params.horizon,
        params.train_end, params.val_end, params.end,
        params.rolling_window, params.rolling_weights, params.gamma, params.normalize,
    )
    for split in ("train", "val", "test"):
        summarize_split(windows[split], split, logger=logger)
    return windows


def _loaders(windows, task: str, batch_size: int):
    train_ds = StockWindowDataset(windows["train"], task=task)
    val_ds = StockWindowDataset(windows["val"], task=task)
    test_ds = StockWindowDataset(windows["test"], task=task)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def _log_complexity(model, tracker, T: int, F: int = 4):
    total, trainable = count_parameters(model)
    example = torch.zeros(1, T, F)
    comp = compute_macs_flops(model, (example,))
    tracker.log(f"Model parameters: {human_count(total)} total "
                f"({human_count(trainable)} trainable) | "
                f"MACs ~ {human_count(comp.get('macs', float('nan')))} | "
                f"FLOPS ~ {human_count(comp.get('flops', float('nan')))}")
    return {"params_total": total, "params_trainable": trainable,
            "macs": comp.get("macs"), "flops": comp.get("flops")}


# --------------------------------------------------------------------------- #
# Single experiments
# --------------------------------------------------------------------------- #
def run_regression(
    params: Params, windows, task: str, model_name: str, tag: str
) -> Tuple[Dict, List[Dict]]:
    """Train + evaluate one regression model; returns (summary, history)."""
    set_seed(params.seed)
    device = get_device(params.device)
    p = copy.deepcopy(params)
    p.model = model_name

    tracker = ExperimentTracker("part1", task, tag=tag, base_dir=params.runs_dir, config=p)
    tracker.log(f"Device: {device}")

    train_loader, val_loader, test_loader = _loaders(windows, task, p.batch_size)
    model = build_part1_model(p, output_size=p.horizon, classifier=False)
    comp = _log_complexity(model, tracker, p.lookback)

    train_summary = train_regressor(
        model, train_loader, val_loader, p, tracker, p.horizon_labels(), device
    )
    plot_training_curves(
        tracker.history,
        [("train_mse", "val_mse", "MSE"),
         ("train_mse", "val_rmse", "RMSE"),
         ("train_mse", "val_diracc", "directional accuracy")],
        tracker.plot_path("training_curves"),
        title=f"{task} / {model_name.upper()} training dynamics",
    )
    test_summary = evaluate_regressor(
        model, test_loader, windows["test"], p.tickers, p.horizon_labels(), tracker, device
    )

    summary = {**comp, **train_summary, **test_summary, "model": model_name, "task": task}
    tracker.finalize(summary)
    return summary, tracker.history


def run_turning(params: Params, windows, model_name: str, tag: str) -> Tuple[Dict, List[Dict]]:
    set_seed(params.seed)
    device = get_device(params.device)
    p = copy.deepcopy(params)
    p.model = model_name

    tracker = ExperimentTracker("part1", "turning", tag=tag, base_dir=params.runs_dir, config=p)
    tracker.log(f"Device: {device}")

    train_loader, val_loader, test_loader = _loaders(windows, "turning", p.batch_size)
    model = build_part1_model(p, output_size=1, classifier=True)
    comp = _log_complexity(model, tracker, p.lookback)

    # class-balancing weight from the training split
    labels = windows["train"].labels
    pos = float(labels.sum())
    neg = float(len(labels) - pos)
    pos_weight = (neg / pos) if pos > 0 else 1.0
    tracker.log(f"Train buy-rate: {pos / max(1, len(labels)):.4f} "
                f"({int(pos)} buy / {int(neg)} pass)")

    train_summary = train_classifier(
        model, train_loader, val_loader, p, tracker, pos_weight, device
    )
    plot_training_curves(
        tracker.history,
        [("train_loss", "val_f1", "F1 / loss"),
         ("train_loss", "val_avg_precision", "average precision"),
         ("train_loss", "val_roc_auc", "ROC AUC")],
        tracker.plot_path("training_curves"),
        title=f"turning / bi-{model_name.upper()} training dynamics",
    )
    test_summary = evaluate_classifier(
        model, test_loader, windows["test"], p.tickers, tracker, device
    )
    summary = {**comp, **train_summary, **test_summary, "model": f"bi-{model_name}"}
    tracker.finalize(summary)
    return summary, tracker.history


# --------------------------------------------------------------------------- #
# Stability analysis for (b) vs (c)
# --------------------------------------------------------------------------- #
def _roughness(history: List[Dict], key: str) -> float:
    """Mean absolute epoch-to-epoch change of a metric (lower = smoother)."""
    vals = np.array([h[key] for h in history if key in h], dtype=float)
    if len(vals) < 2:
        return float("nan")
    return float(np.mean(np.abs(np.diff(vals))))


def _tail_std(history: List[Dict], key: str, k: int = 10) -> float:
    vals = np.array([h[key] for h in history if key in h], dtype=float)
    if len(vals) == 0:
        return float("nan")
    return float(np.std(vals[-k:]))


def stability_report(
    params: Params, windows, summary_dir: str,
    fc_summary: Dict, fc_hist: List[Dict],
    ro_summary: Dict, ro_hist: List[Dict],
    logger=print,
) -> None:
    """Compare (b) exact-return vs (c) rolling-average targets."""
    os.makedirs(summary_dir, exist_ok=True)

    var_forecast = float(np.var(windows["train"].Y))
    var_rolling = float(np.var(windows["train"].Y_roll))  # type: ignore[attr-defined]

    df = pd.DataFrame([
        {"scenario": "(b) d-day return", "target_var": var_forecast,
         "test_MSE": fc_summary["test_mse"], "test_RMSE": fc_summary["test_rmse"],
         "val_loss_roughness": _roughness(fc_hist, "val_mse"),
         "val_loss_tail_std": _tail_std(fc_hist, "val_mse"),
         "best_epoch": fc_summary["best_epoch"]},
        {"scenario": "(c) rolling avg (l=%d)" % params.rolling_window, "target_var": var_rolling,
         "test_MSE": ro_summary["test_mse"], "test_RMSE": ro_summary["test_rmse"],
         "val_loss_roughness": _roughness(ro_hist, "val_mse"),
         "val_loss_tail_std": _tail_std(ro_hist, "val_mse"),
         "best_epoch": ro_summary["best_epoch"]},
    ])
    save_table(df, os.path.join(summary_dir, "stability_b_vs_c.csv"))
    logger("\n(b) vs (c) stability comparison:\n" + df.to_string(index=False))

    more_stable = "(c)" if df.loc[1, "val_loss_roughness"] < df.loc[0, "val_loss_roughness"] else "(b)"
    lower_mse = "(c)" if ro_summary["test_mse"] < fc_summary["test_mse"] else "(b)"
    logger(f"\nConclusion: target variance {var_rolling:.2e} (c) vs {var_forecast:.2e} (b); "
           f"smoother val-loss curve -> {more_stable}; lower test MSE -> {lower_mse}.")

    # overlay validation-loss curves
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot([h["epoch"] for h in fc_hist], [h["val_mse"] for h in fc_hist],
            color=PALETTE[0], linewidth=2, label="(b) d-day return")
    ax.plot([h["epoch"] for h in ro_hist], [h["val_mse"] for h in ro_hist],
            color=PALETTE[1], linewidth=2, label="(c) rolling average")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MSE")
    ax.set_title("Validation MSE: exact d-day return (b) vs rolling average (c)")
    ax.legend()
    _save(fig, os.path.join(summary_dir, "val_mse_b_vs_c.png"))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run_part1(params: Params) -> None:
    windows = prepare_data(params)

    if params.task == "forecast":
        run_regression(params, windows, "forecast", params.model,
                       tag=params.tag or params.model)

    elif params.task == "rolling":
        run_regression(params, windows, "rolling", params.model,
                       tag=params.tag or params.model)

    elif params.task == "turning":
        run_turning(params, windows, params.model, tag=params.tag or f"bi-{params.model}")

    elif params.task == "all_part1":
        results = {}

        # (b) forecast: LSTM and GRU
        fc_lstm, h_fc_lstm = run_regression(params, windows, "forecast", "lstm", tag="lstm")
        fc_gru, h_fc_gru = run_regression(params, windows, "forecast", "gru", tag="gru")
        results["forecast_lstm"], results["forecast_gru"] = fc_lstm, fc_gru

        # (c) rolling: LSTM and GRU
        ro_lstm, h_ro_lstm = run_regression(params, windows, "rolling", "lstm", tag="lstm")
        ro_gru, h_ro_gru = run_regression(params, windows, "rolling", "gru", tag="gru")
        results["rolling_lstm"], results["rolling_gru"] = ro_lstm, ro_gru

        # (d) turning point: bi-LSTM and bi-GRU
        tp_lstm, _ = run_turning(params, windows, "lstm", tag="bi-lstm")
        tp_gru, _ = run_turning(params, windows, "gru", tag="bi-gru")
        results["turning_lstm"], results["turning_gru"] = tp_lstm, tp_gru

        summary_dir = os.path.join(params.runs_dir, "part1", "_summary")
        os.makedirs(summary_dir, exist_ok=True)

        # cross-model regression comparison table
        reg_rows = []
        for key in ["forecast_lstm", "forecast_gru", "rolling_lstm", "rolling_gru"]:
            s = results[key]
            reg_rows.append({
                "experiment": key, "model": s["model"], "task": s["task"],
                "params": s["params_total"],
                "test_MSE": s["test_mse"], "test_RMSE": s["test_rmse"],
                "test_MAE": s["test_mae"], "DirAcc": s["test_diracc"],
                "best_epoch": s["best_epoch"],
            })
        save_table(pd.DataFrame(reg_rows), os.path.join(summary_dir, "regression_comparison.csv"))

        # turning-point comparison table
        tp_rows = []
        for key in ["turning_lstm", "turning_gru"]:
            s = results[key]
            tp_rows.append({
                "experiment": key, "model": s["model"], "params": s["params_total"],
                "test_F1": s["test_f1"], "precision": s["test_precision"],
                "recall": s["test_recall"], "AUC": s["test_roc_auc"],
                "AP": s["test_avg_precision"], "buy_rate": s["test_buy_rate"],
            })
        save_table(pd.DataFrame(tp_rows), os.path.join(summary_dir, "turning_comparison.csv"))

        # (b) vs (c) stability — use the LSTM runs
        stability_report(params, windows, summary_dir,
                         fc_lstm, h_fc_lstm, ro_lstm, h_ro_lstm)

        print(f"\nPart 1 summary tables written to {summary_dir}")
