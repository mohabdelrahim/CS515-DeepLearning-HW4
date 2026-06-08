"""
Part 1 evaluation and figure generation.

Produces, for the test split:
* regression - overall + per-horizon + per-ticker metric tables (CSV/Markdown),
  predicted-vs-actual scatter, residual histograms, per-horizon RMSE/MAE bars,
  and a predicted-vs-actual time-series overlay for one representative ticker;
* classification - metrics at the default and the F1-optimal threshold,
  confusion matrix, ROC/PR curves, a threshold sweep, per-ticker metrics, and a
  buy-signal timeline drawn on the ticker's price path.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from part1.data import WindowedData
from part1.train import predict_classifier, predict_regressor
from utils import (
    classification_metrics,
    plot_confusion_matrix,
    plot_per_horizon_bars,
    plot_pred_vs_true_scatter,
    plot_residual_hist,
    plot_roc_pr,
    plot_timeseries_overlay,
    regression_metrics,
    save_table,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from utils import PALETTE, _save  # noqa: E402


def evaluate_regressor(
    model, test_loader, data: WindowedData, tickers: List[str],
    horizon_labels: List[str], tracker, device
) -> Dict[str, float]:
    y_true, y_pred, idx = predict_regressor(model, test_loader, device)
    np.savez_compressed(tracker.array_path("test_predictions"),
                        y_true=y_true, y_pred=y_pred, idx=idx)

    overall = regression_metrics(y_true, y_pred, horizon_labels)

    # ---- per-horizon table ------------------------------------------------
    rows = []
    for h in horizon_labels:
        rows.append({
            "horizon": h,
            "MSE": overall[f"mse_{h}"],
            "RMSE": overall[f"rmse_{h}"],
            "MAE": overall[f"mae_{h}"],
            "R2": overall[f"r2_{h}"],
            "DirAcc": overall[f"diracc_{h}"],
        })
    rows.append({
        "horizon": "overall", "MSE": overall["mse_overall"],
        "RMSE": overall["rmse_overall"], "MAE": overall["mae_overall"],
        "R2": float("nan"), "DirAcc": overall["diracc_overall"],
    })
    df_h = pd.DataFrame(rows)
    save_table(df_h, tracker.dir + "/metrics_per_horizon.csv")
    tracker.log("\nPer-horizon test metrics:\n" + df_h.to_string(index=False))

    # ---- per-ticker table -------------------------------------------------
    tick_idx = data.ticker_idx[idx]
    prows = []
    for ti, name in enumerate(tickers):
        mask = tick_idx == ti
        if mask.sum() == 0:
            continue
        m = regression_metrics(y_true[mask], y_pred[mask], horizon_labels)
        prows.append({
            "ticker": name, "n": int(mask.sum()),
            "MSE": m["mse_overall"], "RMSE": m["rmse_overall"],
            "MAE": m["mae_overall"], "DirAcc": m["diracc_overall"],
        })
    df_t = pd.DataFrame(prows)
    save_table(df_t, tracker.dir + "/metrics_per_ticker.csv")
    tracker.log("\nPer-ticker test metrics:\n" + df_t.to_string(index=False))

    # ---- figures ----------------------------------------------------------
    plot_pred_vs_true_scatter(
        y_true, y_pred, horizon_labels,
        tracker.plot_path("pred_vs_true_scatter"),
        title=f"{tracker.task}: predicted vs actual returns (test)",
    )
    plot_residual_hist(
        y_true, y_pred, horizon_labels,
        tracker.plot_path("residual_hist"),
        title=f"{tracker.task}: residual distribution (test)",
    )
    plot_per_horizon_bars(
        {"RMSE": [overall[f"rmse_{h}"] for h in horizon_labels],
         "MAE": [overall[f"mae_{h}"] for h in horizon_labels]},
        horizon_labels, tracker.plot_path("per_horizon_error"),
        ylabel="error", title=f"{tracker.task}: per-horizon error (test)",
    )

    # time-series overlay for the first ticker, horizon d=1
    ti0 = 0
    mask = tick_idx == ti0
    if mask.sum() > 3:
        order = np.argsort(data.dates[idx][mask])
        dates0 = data.dates[idx][mask][order]
        plot_timeseries_overlay(
            dates0, y_true[mask][:, 0][order], y_pred[mask][:, 0][order],
            tracker.plot_path("timeseries_overlay_d1"),
            title=f"{tracker.task}: {tickers[ti0]} 1-day return, predicted vs actual (test)",
            ylabel="1-day return",
        )

    summary = {
        "test_mse": overall["mse_overall"],
        "test_rmse": overall["rmse_overall"],
        "test_mae": overall["mae_overall"],
        "test_diracc": overall["diracc_overall"],
    }
    for h in horizon_labels:
        summary[f"test_mse_{h}"] = overall[f"mse_{h}"]
    return summary


def evaluate_classifier(
    model, test_loader, data: WindowedData, tickers: List[str], tracker, device
) -> Dict[str, float]:
    y_true, y_score, idx = predict_classifier(model, test_loader, device)
    np.savez_compressed(tracker.array_path("test_predictions"),
                        y_true=y_true, y_score=y_score, idx=idx)

    # default threshold + F1-optimal threshold
    m_default = classification_metrics(y_true, y_score, threshold=0.5)
    thresholds = np.linspace(0.05, 0.95, 19)
    f1s = []
    from sklearn.metrics import f1_score
    for th in thresholds:
        f1s.append(f1_score(y_true, (y_score >= th).astype(int), zero_division=0))
    best_th = float(thresholds[int(np.argmax(f1s))])
    m_best = classification_metrics(y_true, y_score, threshold=best_th)

    df = pd.DataFrame([
        {"threshold": 0.5, **{k: m_default[k] for k in
         ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]}},
        {"threshold": round(best_th, 3), **{k: m_best[k] for k in
         ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]}},
    ])
    save_table(df, tracker.dir + "/metrics_thresholds.csv")
    tracker.log("\nTurning-point test metrics:\n" + df.to_string(index=False))

    # ---- per-ticker -------------------------------------------------------
    tick_idx = data.ticker_idx[idx]
    prows = []
    for ti, name in enumerate(tickers):
        mask = tick_idx == ti
        if mask.sum() == 0:
            continue
        mm = classification_metrics(y_true[mask], y_score[mask], threshold=best_th)
        prows.append({
            "ticker": name, "n": int(mask.sum()),
            "buy_rate": float(np.mean(y_true[mask])),
            "F1": mm["f1"], "precision": mm["precision"],
            "recall": mm["recall"], "AUC": mm["roc_auc"],
        })
    df_t = pd.DataFrame(prows)
    save_table(df_t, tracker.dir + "/metrics_per_ticker.csv")
    tracker.log("\nPer-ticker turning-point metrics (F1-optimal threshold):\n"
                + df_t.to_string(index=False))

    # ---- figures ----------------------------------------------------------
    cm = np.array([[m_best["tn"], m_best["fp"]], [m_best["fn"], m_best["tp"]]])
    plot_confusion_matrix(cm, ["pass", "buy"], tracker.plot_path("confusion_matrix"),
                          title=f"Turning-point confusion (th={best_th:.2f})")
    plot_roc_pr(y_true, y_score, tracker.plot_path("roc_pr"),
                title="Turning-point ROC / PR (test)")

    # threshold sweep
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, f1s, color=PALETTE[2], linewidth=2, marker="o", ms=3, label="F1")
    ax.axvline(best_th, color="k", linestyle="--", linewidth=1,
               label=f"best th = {best_th:.2f}")
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("F1 score")
    ax.set_title("Turning-point threshold sweep (test)")
    ax.legend()
    _save(fig, tracker.plot_path("threshold_sweep"))

    # buy-signal timeline on the first ticker's price path
    ti0 = 0
    mask = tick_idx == ti0
    if mask.sum() > 3:
        order = np.argsort(data.dates[idx][mask])
        dates0 = data.dates[idx][mask][order]
        price0 = data.anchor_close[idx][mask][order]
        true0 = y_true[mask][order]
        pred0 = (y_score[mask][order] >= best_th).astype(int)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(dates0, price0, color="#444", linewidth=1.2, label="close price")
        tp = (pred0 == 1) & (true0 == 1)
        fp = (pred0 == 1) & (true0 == 0)
        ax.scatter(dates0[tp], price0[tp], color=PALETTE[2], s=22, label="buy (correct)", zorder=3)
        ax.scatter(dates0[fp], price0[fp], color=PALETTE[1], s=22, marker="x",
                   label="buy (false alarm)", zorder=3)
        ax.set_xlabel("date")
        ax.set_ylabel("price")
        ax.set_title(f"Predicted buy signals on {tickers[ti0]} (test)")
        ax.legend()
        fig.autofmt_xdate()
        _save(fig, tracker.plot_path("signal_timeline"))

    summary = {
        "test_f1": m_best["f1"],
        "test_precision": m_best["precision"],
        "test_recall": m_best["recall"],
        "test_roc_auc": m_best["roc_auc"],
        "test_avg_precision": m_best["avg_precision"],
        "best_threshold": best_th,
        "test_buy_rate": float(np.mean(y_true)),
    }
    return summary
