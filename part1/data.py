"""
Part 1 data pipeline: download / cache stock OHLC data, build leakage-safe
sliding-window samples, and construct the three target formulations required by
the assignment.

Leakage safety:
    A window with anchor index t is assigned to a chronological split only
    if BOTH date[t] and the horizon end date[t+D] fall inside that
    split's date range. Windows that straddle a split boundary are dropped.
    Inputs are always days <= t (real history), so no future information ever
    enters the features, and no training target ever reaches into validation /
    test.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")

PRICE_COLS = ["Open", "High", "Low", "Close"]


# --------------------------------------------------------------------------- #
# Data acquisition
# --------------------------------------------------------------------------- #
def _cache_path(data_dir: str, ticker: str, start: str, end: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    safe = f"{ticker}_{start}_{end}".replace(":", "-")
    return os.path.join(data_dir, f"{safe}.csv")


def _download_yfinance(ticker: str, start: str, end: str, retries: int = 3) -> Optional[pd.DataFrame]:
    """Try to download a single ticker via yfinance; return None on failure."""
    try:
        import yfinance as yf
    except ImportError:
        return None

    for attempt in range(retries):
        try:
            df = yf.download(
                ticker, start=start, end=end, progress=False, auto_adjust=True
            )
            if df is None or len(df) == 0:
                continue
            # yfinance may return a MultiIndex column frame for a single ticker.
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.rename(columns=str.title)
            cols = [c for c in PRICE_COLS if c in df.columns]
            if len(cols) < 4:
                continue
            df = df[cols].dropna()
            df.index = pd.to_datetime(df.index)
            return df
        except Exception:
            continue
    return None


def make_synthetic_ohlc(
    ticker: str, start: str, end: str, seed: int, market_factor: np.ndarray
) -> pd.DataFrame:
    """Generate realistic OHLC data for one ticker.

    The log-return on each day mixes a shared market factor (so tickers are
    cross-correlated) with idiosyncratic noise modulated by a slowly varying
    stochastic volatility and rare jump events. High/Low are constructed to
    respect high >= max(open, close) and low <= min(open, close).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    mu = rng.uniform(0.05, 0.18) / 252.0           # annual drift -> daily
    base_vol = rng.uniform(0.18, 0.42) / np.sqrt(252.0)
    beta = rng.uniform(0.6, 1.3)                    # market exposure

    # slowly varying (regime) volatility multiplier in [0.6, 1.8]
    vol_walk = np.cumsum(rng.normal(0, 0.03, n))
    vol_mult = 1.0 + 0.4 * np.sin(vol_walk)
    vol_mult = np.clip(vol_mult, 0.6, 1.8)

    idio = rng.normal(0, 1, n) * base_vol * vol_mult
    jumps = rng.binomial(1, 0.01, n) * rng.normal(0, 0.06, n)
    log_ret = mu + beta * market_factor + idio + jumps

    close = float(rng.uniform(40, 400)) * np.exp(np.cumsum(log_ret))

    # Open = previous close with a small overnight gap.
    prev_close = np.concatenate([[close[0]], close[:-1]])
    gap = rng.normal(0, base_vol * 0.5, n)
    open_ = prev_close * np.exp(gap)

    hi_noise = np.abs(rng.normal(0, base_vol * 0.8, n))
    lo_noise = np.abs(rng.normal(0, base_vol * 0.8, n))
    high = np.maximum(open_, close) * np.exp(hi_noise)
    low = np.minimum(open_, close) * np.exp(-lo_noise)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close}, index=dates
    )
    return df


def load_prices(
    tickers: List[str],
    start: str,
    end: str,
    data_dir: str = "data",
    synthetic: bool = False,
    cache: bool = True,
    seed: int = 42,
    logger=print,
) -> Dict[str, pd.DataFrame]:
    """Load OHLC frames for each ticker (cache -> yfinance -> synthetic)."""
    # Shared market factor for synthetic generation (keeps tickers correlated).
    rng = np.random.default_rng(seed)
    n_bdays = len(pd.bdate_range(start=start, end=end))
    market_factor = rng.normal(0, 0.008, n_bdays)

    frames: Dict[str, pd.DataFrame] = {}
    used_synthetic = False
    for i, tk in enumerate(tickers):
        cpath = _cache_path(data_dir, tk, start, end)
        if cache and os.path.exists(cpath):
            df = pd.read_csv(cpath, index_col=0, parse_dates=True)
            logger(f"  [{tk}] loaded {len(df)} rows from cache {cpath}")
            frames[tk] = df
            continue

        df = None
        if not synthetic:
            df = _download_yfinance(tk, start, end)
            if df is not None:
                logger(f"  [{tk}] downloaded {len(df)} rows via yfinance")

        if df is None:
            df = make_synthetic_ohlc(tk, start, end, seed + i, market_factor)
            used_synthetic = True
            logger(f"  [{tk}] generated {len(df)} synthetic rows (yfinance unavailable)")

        if cache:
            df.to_csv(cpath)
        frames[tk] = df

    if used_synthetic:
        logger("  NOTE: one or more tickers used SYNTHETIC data "
               "(set --synthetic false and ensure network access for real data).")
    return frames


# --------------------------------------------------------------------------- #
# Rolling-average weights
# --------------------------------------------------------------------------- #
def rolling_weights(l: int, kind: str = "linear") -> np.ndarray:
    """Return normalised weights w_0..w_l (sum to 1, w_0 = target day)."""
    idx = np.arange(l + 1)
    if kind == "uniform":
        w = np.ones(l + 1)
    elif kind == "exp":
        w = np.exp(-idx / max(1.0, l / 2.0))
    else:  # linear decay favouring the target day (j=0)
        w = (l + 1 - idx).astype(float)
    return w / w.sum()


# --------------------------------------------------------------------------- #
# Window construction
# --------------------------------------------------------------------------- #
@dataclass
class WindowedData:
    """Container for the built windows of a single split."""
    X: np.ndarray              # (N, T, F)  normalised inputs
    Y: np.ndarray              # (N, D)      regression targets (forecast/rolling)
    labels: np.ndarray         # (N,)        binary turning-point labels
    max_gross: np.ndarray      # (N,)        max_d gross ratio (analysis)
    ticker_idx: np.ndarray     # (N,)        ticker index
    dates: np.ndarray          # (N,)        anchor date (np.datetime64)
    anchor_close: np.ndarray   # (N,)        p^t (de-normalisation reference)

    def __len__(self) -> int:
        return len(self.X)


def _which_split(date, train_end, val_end) -> str:
    if date <= train_end:
        return "train"
    if date <= val_end:
        return "val"
    return "test"


def build_windows(
    frames: Dict[str, pd.DataFrame],
    tickers: List[str],
    lookback: int,
    horizon: int,
    train_end: str,
    val_end: str,
    end: str,
    rolling_l: int,
    rolling_kind: str,
    gamma: float,
    normalize: str,
) -> Tuple[Dict[str, WindowedData], List[str], np.ndarray]:
    """Build leakage-safe train/val/test windows pooled across all tickers."""
    train_end = pd.Timestamp(train_end)
    val_end = pd.Timestamp(val_end)
    w = rolling_weights(rolling_l, rolling_kind)

    buckets: Dict[str, Dict[str, list]] = {
        s: {k: [] for k in
            ["X", "Y", "labels", "max_gross", "ticker_idx", "dates", "anchor_close"]}
        for s in ("train", "val", "test")
    }

    for ti, tk in enumerate(tickers):
        df = frames[tk].sort_index()
        feats = df[PRICE_COLS].to_numpy(dtype=np.float64)   # (L, F)
        close = df["Close"].to_numpy(dtype=np.float64)
        high = df["High"].to_numpy(dtype=np.float64)
        dates = df.index.to_numpy()
        L = len(df)

        for t in range(lookback - 1, L - horizon):
            anchor_date = df.index[t]
            end_date = df.index[t + horizon]
            s_anchor = _which_split(anchor_date, train_end, val_end)
            s_end = _which_split(end_date, train_end, val_end)
            if s_anchor != s_end:
                continue  # straddles a boundary -> drop (no leakage)
            split = s_anchor

            window = feats[t - lookback + 1: t + 1]          # (T, F)
            c = close[t]
            if c <= 0:
                continue

            # ---- normalise input window --------------------------------
            if normalize == "zscore":
                x = window  # standardised later with train statistics
            else:  # "anchor": scale-invariant pattern relative to p^t
                x = window / c - 1.0

            # ---- regression targets ------------------------------------
            future_close = close[t + 1: t + horizon + 1]     # (D,)
            y_forecast = future_close / c - 1.0

            y_roll = np.empty(horizon, dtype=np.float64)
            for d in range(1, horizon + 1):
                # weighted average of p^{t+d-j}, j=0..l
                acc = 0.0
                for j in range(rolling_l + 1):
                    acc += w[j] * close[t + d - j]
                y_roll[d - 1] = acc / c - 1.0

            # ---- turning-point label (gross ratio with high price) -----
            gross = high[t + 1: t + horizon + 1] / c         # (D,)
            max_gross = float(gross.max())
            label = 1 if max_gross >= gamma else 0

            b = buckets[split]
            b["X"].append(x.astype(np.float32))
            b["Y"].append(y_forecast.astype(np.float32))  # default; rolling stored separately
            b["labels"].append(label)
            b["max_gross"].append(max_gross)
            b["ticker_idx"].append(ti)
            b["dates"].append(anchor_date.to_datetime64())
            b["anchor_close"].append(c)
            # stash the rolling target alongside via a parallel list
            b.setdefault("Y_roll", []).append(y_roll.astype(np.float32))

    out: Dict[str, WindowedData] = {}
    for split, b in buckets.items():
        if len(b["X"]) == 0:
            out[split] = WindowedData(
                X=np.zeros((0, lookback, len(PRICE_COLS)), np.float32),
                Y=np.zeros((0, horizon), np.float32),
                labels=np.zeros((0,), np.int64),
                max_gross=np.zeros((0,), np.float32),
                ticker_idx=np.zeros((0,), np.int64),
                dates=np.zeros((0,), "datetime64[ns]"),
                anchor_close=np.zeros((0,), np.float64),
            )
            continue
        out[split] = WindowedData(
            X=np.stack(b["X"]),
            Y=np.stack(b["Y"]),
            labels=np.asarray(b["labels"], dtype=np.int64),
            max_gross=np.asarray(b["max_gross"], dtype=np.float32),
            ticker_idx=np.asarray(b["ticker_idx"], dtype=np.int64),
            dates=np.asarray(b["dates"], dtype="datetime64[ns]"),
            anchor_close=np.asarray(b["anchor_close"], dtype=np.float64),
        )
        # attach rolling targets as an extra attribute
        out[split].Y_roll = np.stack(b["Y_roll"])  # type: ignore[attr-defined]

    # ---- optional global z-score standardisation (train stats only) -------
    if normalize == "zscore" and len(out["train"]) > 0:
        mu = out["train"].X.reshape(-1, out["train"].X.shape[-1]).mean(0)
        sd = out["train"].X.reshape(-1, out["train"].X.shape[-1]).std(0) + 1e-8
        for split in out:
            if len(out[split]) > 0:
                out[split].X = ((out[split].X - mu) / sd).astype(np.float32)
        feat_stats = np.stack([mu, sd])
    else:
        feat_stats = np.zeros((2, len(PRICE_COLS)))

    return out, list(PRICE_COLS), feat_stats


# --------------------------------------------------------------------------- #
# Torch dataset
# --------------------------------------------------------------------------- #
class StockWindowDataset(Dataset):
    """Wraps a WindowedData split for a chosen task.

    task = "forecast" -> targets are the d-day returns Y
    task = "rolling"  -> targets are the rolling-average returns Y_roll
    task = "turning"  -> targets are the binary buy/pass labels
    """

    def __init__(self, data: WindowedData, task: str = "forecast"):
        self.data = data
        self.task = task

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.data.X[i])
        if self.task == "turning":
            y = torch.tensor(self.data.labels[i], dtype=torch.float32)
        elif self.task == "rolling":
            y = torch.from_numpy(self.data.Y_roll[i])  # type: ignore[attr-defined]
        else:
            y = torch.from_numpy(self.data.Y[i])
        return x, y, i


def summarize_split(data: WindowedData, name: str, logger=print) -> Dict[str, float]:
    """Log and return summary statistics for one split (size, target stats)."""
    info: Dict[str, float] = {"n": len(data)}
    if len(data) == 0:
        logger(f"  {name:5s}: 0 windows")
        return info
    pos_rate = float(np.mean(data.labels))
    info["positive_rate"] = pos_rate
    info["date_min"] = str(np.datetime_as_string(data.dates.min(), unit="D"))
    info["date_max"] = str(np.datetime_as_string(data.dates.max(), unit="D"))
    info["ret_mean"] = float(np.mean(data.Y))
    info["ret_std"] = float(np.std(data.Y))
    logger(
        f"  {name:5s}: {len(data):6d} windows | "
        f"{info['date_min']} -> {info['date_max']} | "
        f"buy-rate={pos_rate:.3f} | ret mean/std={info['ret_mean']:+.4f}/{info['ret_std']:.4f}"
    )
    return info
