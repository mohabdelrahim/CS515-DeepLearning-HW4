"""
Part 1 training / inference loops.

Two trainers are provided, sharing the same optimiser / scheduler / early-
stopping / logging machinery through the ExperimentTracker:

* train_regressor  - minimises MSE between predicted and actual return
  ratios (tasks forecast and rolling). Monitors validation MSE.
* train_classifier - minimises class-balanced BCE for the buy/pass
  turning-point task. Monitors validation average-precision (robust to the
  heavy class imbalance typical of a 10%-in-5-days buy rule).

Both trainers record a complete per-epoch metric history and checkpoint the
best model, so a run can always be inspected or resumed afterwards.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils import classification_metrics, regression_metrics


def make_optimizer(model: nn.Module, params) -> torch.optim.Optimizer:
    kwargs = dict(lr=params.learning_rate, weight_decay=params.weight_decay)
    if params.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    return torch.optim.Adam(model.parameters(), **kwargs)


def make_scheduler(optimizer, params):
    if params.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params.epochs)
    if params.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, params.epochs // 4), gamma=0.5)
    return None


# --------------------------------------------------------------------------- #
# Regression (forecast / rolling)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_regressor(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, sample_index) over a loader."""
    model.eval()
    ys, ps, idxs = [], [], []
    for x, y, idx in loader:
        x = x.to(device)
        out = model(x).cpu().numpy()
        ps.append(out)
        ys.append(y.numpy())
        idxs.append(idx.numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(idxs)


def train_regressor(
    model, train_loader, val_loader, params, tracker, horizon_labels: List[str], device
) -> Dict[str, float]:
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = make_optimizer(model, params)
    scheduler = make_scheduler(optimizer, params)

    best_val = math.inf
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    tracker.log(f"\n=== Training {params.model.upper()} regressor "
                f"({tracker.task}) for up to {params.epochs} epochs ===")

    for epoch in range(1, params.epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for bi, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            if params.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            n += x.size(0)

        tr_loss = run_loss / max(1, n)

        yv, pv, _ = predict_regressor(model, val_loader, device)
        val_metrics = regression_metrics(yv, pv, horizon_labels)
        val_loss = val_metrics["mse_overall"]
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        tracker.update_history(epoch, {
            "train_mse": tr_loss,
            "val_mse": val_loss,
            "val_rmse": val_metrics["rmse_overall"],
            "val_mae": val_metrics["mae_overall"],
            "val_diracc": val_metrics["diracc_overall"],
            "lr": lr_now,
        })
        tracker.log(f"Epoch {epoch:3d}/{params.epochs} | "
                    f"train MSE {tr_loss:.6f} | val MSE {val_loss:.6f} | "
                    f"val RMSE {val_metrics['rmse_overall']:.6f} | "
                    f"dir-acc {val_metrics['diracc_overall']:.3f} | lr {lr_now:.2e}")

        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
            tracker.save_checkpoint(
                {"model": best_state, "epoch": epoch, "val_mse": val_loss}, "best.pth"
            )
        else:
            epochs_no_improve += 1

        tracker.save_checkpoint({"model": model.state_dict(), "epoch": epoch}, "last.pth")

        if params.patience > 0 and epochs_no_improve >= params.patience:
            tracker.log(f"Early stopping at epoch {epoch} "
                        f"(no val improvement for {params.patience} epochs).")
            break

    model.load_state_dict(best_state)
    tracker.log(f"Best val MSE {best_val:.6f} at epoch {best_epoch}.")
    return {"best_val_mse": best_val, "best_epoch": best_epoch}


# --------------------------------------------------------------------------- #
# Classification (turning point)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_classifier(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_score, sample_index); y_score are sigmoid probabilities."""
    model.eval()
    ys, ss, idxs = [], [], []
    for x, y, idx in loader:
        x = x.to(device)
        logit = model(x)
        prob = torch.sigmoid(logit).cpu().numpy()
        ss.append(prob)
        ys.append(y.numpy())
        idxs.append(idx.numpy())
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(idxs)


def train_classifier(
    model, train_loader, val_loader, params, tracker, pos_weight: float, device
) -> Dict[str, float]:
    model.to(device)
    pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = make_optimizer(model, params)
    scheduler = make_scheduler(optimizer, params)

    best_ap = -math.inf
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    tracker.log(f"\n=== Training bi-directional {params.model.upper()} "
                f"turning-point classifier for up to {params.epochs} epochs "
                f"(pos_weight={pos_weight:.2f}) ===")

    for epoch in range(1, params.epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logit = model(x)
            loss = criterion(logit, y)
            loss.backward()
            if params.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            n += x.size(0)
        tr_loss = run_loss / max(1, n)

        yv, sv, _ = predict_classifier(model, val_loader, device)
        m = classification_metrics(yv, sv, threshold=0.5)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        tracker.update_history(epoch, {
            "train_loss": tr_loss,
            "val_f1": m["f1"],
            "val_precision": m["precision"],
            "val_recall": m["recall"],
            "val_roc_auc": m["roc_auc"],
            "val_avg_precision": m["avg_precision"],
            "val_accuracy": m["accuracy"],
            "lr": lr_now,
        })
        tracker.log(f"Epoch {epoch:3d}/{params.epochs} | loss {tr_loss:.4f} | "
                    f"val F1 {m['f1']:.3f} | AP {m['avg_precision']:.3f} | "
                    f"AUC {m['roc_auc']:.3f} | acc {m['accuracy']:.3f} | lr {lr_now:.2e}")

        if m["avg_precision"] > best_ap + 1e-9:
            best_ap = m["avg_precision"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
            tracker.save_checkpoint(
                {"model": best_state, "epoch": epoch, "val_ap": best_ap}, "best.pth"
            )
        else:
            epochs_no_improve += 1
        tracker.save_checkpoint({"model": model.state_dict(), "epoch": epoch}, "last.pth")

        if params.patience > 0 and epochs_no_improve >= params.patience:
            tracker.log(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    tracker.log(f"Best val average-precision {best_ap:.4f} at epoch {best_epoch}.")
    return {"best_val_ap": best_ap, "best_epoch": best_epoch}
