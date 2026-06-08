"""
Shared utilities.

"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import torch  # noqa: E402

# --------------------------------------------------------------------------- #
# A clean, consistent plotting style used across every figure in the project.
# --------------------------------------------------------------------------- #
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.autolayout": True,
    }
)

# A small categorical palette (color-blind friendly-ish) reused everywhere.
PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
    "#ff7f0e", "#17becf", "#8c564b", "#e377c2",
]


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Fix all RNG seeds for reproducible, deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "cuda") -> torch.device:
    """Resolve a usable device, falling back cuda -> mps -> cpu."""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Model complexity (parameters / MACs / FLOPS)
# --------------------------------------------------------------------------- #
def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_macs_flops(
    model: torch.nn.Module, example_inputs: Sequence[torch.Tensor]
) -> Dict[str, float]:
    """Estimate MACs and FLOPS for a forward pass using thop if available.

    example_inputs is a tuple of tensors passed positionally to the model.
    Recurrent layers are only partially covered by thop; the numbers are
    therefore a *lower-bound estimate* and reported as such. (1 MAC ~ 2 FLOPS.)
    """
    result: Dict[str, float] = {}
    total, trainable = count_parameters(model)
    result["params_total"] = total
    result["params_trainable"] = trainable
    try:
        from thop import profile

        model_was_training = model.training
        model.eval()
        with torch.no_grad():
            macs, _ = profile(model, inputs=tuple(example_inputs), verbose=False)
        if model_was_training:
            model.train()
        result["macs"] = float(macs)
        result["flops"] = float(macs) * 2.0
    except Exception as exc:  # pragma: no cover - thop optional / RNN gaps
        result["macs"] = float("nan")
        result["flops"] = float("nan")
        result["macs_error"] = str(exc)
    return result


def human_count(n: float) -> str:
    """Format a count as e.g. 1.23M / 4.56k."""
    if n != n:  # NaN
        return "n/a"
    for unit, div in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return f"{n:.0f}"


# --------------------------------------------------------------------------- #
# Generic plotting
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, save_path: str) -> str:
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_training_curves(
    history: List[Dict[str, float]],
    metric_pairs: Sequence[Tuple[str, str, str]],
    save_path: str,
    title: str = "Training dynamics",
) -> str:
    """Plot one subplot per (train_key, val_key, ylabel) triple over epochs.

    Missing keys are skipped gracefully so the same helper works for both the
    regression and classification trainers.
    """
    epochs = [h["epoch"] for h in history]
    panels = [p for p in metric_pairs if any(p[0] in h or p[1] in h for h in history)]
    n = max(1, len(panels))
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (train_key, val_key, ylabel) in zip(axes, panels):
        if any(train_key in h for h in history):
            ax.plot(
                epochs,
                [h.get(train_key, np.nan) for h in history],
                color=PALETTE[0],
                label="train",
                linewidth=1.8,
            )
        if any(val_key in h for h in history):
            ax.plot(
                epochs,
                [h.get(val_key, np.nan) for h in history],
                color=PALETTE[1],
                label="validation",
                linewidth=1.8,
            )
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend()
    fig.suptitle(title, y=1.03, fontweight="bold")
    return _save(fig, save_path)


def plot_pred_vs_true_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_labels: Sequence[str],
    save_path: str,
    title: str = "Predicted vs. actual",
) -> str:
    """Scatter of predicted vs. actual returns, one panel per horizon."""
    d = y_true.shape[1]
    cols = min(d, 5)
    rows = int(np.ceil(d / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.2 * rows), squeeze=False)
    for i in range(d):
        ax = axes[i // cols][i % cols]
        yt, yp = y_true[:, i], y_pred[:, i]
        ax.scatter(yt, yp, s=6, alpha=0.35, color=PALETTE[i % len(PALETTE)])
        lo = float(min(yt.min(), yp.min()))
        hi = float(max(yt.max(), yp.max()))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.7)
        ax.set_xlabel("actual")
        ax.set_ylabel("predicted")
        ax.set_title(horizon_labels[i])
    for j in range(d, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(title, y=1.02, fontweight="bold")
    return _save(fig, save_path)


def plot_residual_hist(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_labels: Sequence[str],
    save_path: str,
    title: str = "Residual distribution",
) -> str:
    """Histogram of residuals (pred - true) per horizon."""
    d = y_true.shape[1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i in range(d):
        res = (y_pred[:, i] - y_true[:, i])
        ax.hist(res, bins=60, histtype="step", linewidth=1.6,
                color=PALETTE[i % len(PALETTE)], label=horizon_labels[i])
    ax.axvline(0, color="k", linewidth=1, alpha=0.6)
    ax.set_xlabel("residual (pred - actual)")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    return _save(fig, save_path)


def plot_timeseries_overlay(
    dates: Sequence,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str,
    title: str = "Predicted vs actual return over time",
    ylabel: str = "1-day return",
) -> str:
    """Overlay predicted and actual series over time for a single horizon."""
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.asarray(dates)
    ax.plot(x, y_true, color=PALETTE[0], linewidth=1.3, label="actual")
    ax.plot(x, y_pred, color=PALETTE[1], linewidth=1.3, alpha=0.8, label="predicted")
    ax.axhline(0, color="k", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("date")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.autofmt_xdate()
    return _save(fig, save_path)


def plot_per_horizon_bars(
    metric_by_horizon: Dict[str, Sequence[float]],
    horizon_labels: Sequence[str],
    save_path: str,
    ylabel: str = "value",
    title: str = "Per-horizon metric",
) -> str:
    """Grouped bar chart of one or more metrics across horizons."""
    keys = list(metric_by_horizon.keys())
    n_groups = len(horizon_labels)
    n_series = len(keys)
    width = 0.8 / max(1, n_series)
    x = np.arange(n_groups)
    fig, ax = plt.subplots(figsize=(1.6 * n_groups + 2, 4))
    for s, key in enumerate(keys):
        ax.bar(x + s * width, metric_by_horizon[key], width=width,
               color=PALETTE[s % len(PALETTE)], label=key)
    ax.set_xticks(x + width * (n_series - 1) / 2)
    ax.set_xticklabels(horizon_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if n_series > 1:
        ax.legend()
    return _save(fig, save_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: str,
    title: str = "Confusion matrix",
) -> str:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:d}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, save_path)


def plot_roc_pr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_path: str,
    title: str = "ROC and Precision-Recall",
) -> str:
    """Side-by-side ROC and PR curves with AUC / AP annotations."""
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    fpr, tpr, _ = roc_curve(y_true, y_score)
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = float("nan")
    ax1.plot(fpr, tpr, color=PALETTE[0], linewidth=2, label=f"AUC = {auc:.3f}")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6)
    ax1.set_xlabel("false positive rate")
    ax1.set_ylabel("true positive rate")
    ax1.set_title("ROC curve")
    ax1.legend()

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    try:
        ap = average_precision_score(y_true, y_score)
    except ValueError:
        ap = float("nan")
    base_rate = float(np.mean(y_true))
    ax2.plot(rec, prec, color=PALETTE[1], linewidth=2, label=f"AP = {ap:.3f}")
    ax2.axhline(base_rate, color="k", linestyle="--", linewidth=1, alpha=0.6,
                label=f"base rate = {base_rate:.3f}")
    ax2.set_xlabel("recall")
    ax2.set_ylabel("precision")
    ax2.set_title("Precision-Recall curve")
    ax2.legend()

    fig.suptitle(title, y=1.02, fontweight="bold")
    return _save(fig, save_path)


# --------------------------------------------------------------------------- #
# Metric computation
# --------------------------------------------------------------------------- #
def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, horizon_labels: Optional[Sequence[str]] = None
) -> Dict[str, float]:
    """Per-horizon and overall MSE/RMSE/MAE/R2 plus directional accuracy.

    Directional accuracy = fraction of samples where the predicted return has
    the same sign as the actual return (a finance-relevant metric on top of MSE).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    d = y_true.shape[1]
    if horizon_labels is None:
        horizon_labels = [f"d={i + 1}" for i in range(d)]

    out: Dict[str, float] = {}
    eps = 1e-12
    for i in range(d):
        yt, yp = y_true[:, i], y_pred[:, i]
        err = yp - yt
        mse = float(np.mean(err ** 2))
        var = float(np.var(yt))
        out[f"mse_{horizon_labels[i]}"] = mse
        out[f"rmse_{horizon_labels[i]}"] = float(np.sqrt(mse))
        out[f"mae_{horizon_labels[i]}"] = float(np.mean(np.abs(err)))
        out[f"r2_{horizon_labels[i]}"] = float(1.0 - mse / (var + eps))
        out[f"diracc_{horizon_labels[i]}"] = float(np.mean(np.sign(yp) == np.sign(yt)))

    out["mse_overall"] = float(np.mean((y_pred - y_true) ** 2))
    out["rmse_overall"] = float(np.sqrt(out["mse_overall"]))
    out["mae_overall"] = float(np.mean(np.abs(y_pred - y_true)))
    out["diracc_overall"] = float(np.mean(np.sign(y_pred) == np.sign(y_true)))
    return out


def classification_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Accuracy / precision / recall / F1 / ROC-AUC / average-precision."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_score >= threshold).astype(int)

    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "positive_rate": float(np.mean(y_true)),
        "pred_positive_rate": float(np.mean(y_pred)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    except ValueError:
        out["roc_auc"] = float("nan")
    try:
        out["avg_precision"] = float(average_precision_score(y_true, y_score))
    except ValueError:
        out["avg_precision"] = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out["tn"], out["fp"], out["fn"], out["tp"] = (
        int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    )
    return out


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def save_table(df, csv_path: str, also_markdown: bool = True) -> None:
    """Save a pandas DataFrame as CSV and (optionally) a Markdown table."""
    df.to_csv(csv_path, index=False)
    if also_markdown:
        md_path = csv_path.replace(".csv", ".md")
        try:
            with open(md_path, "w") as f:
                f.write(df.to_markdown(index=False))
        except Exception:
            # to_markdown needs `tabulate`; fall back to a plain text dump.
            with open(md_path, "w") as f:
                f.write(df.to_string(index=False))
