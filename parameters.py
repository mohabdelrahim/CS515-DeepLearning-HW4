"""
Hyper-parameter definitions.

One --task switch selects which experiment to run:

    Part 1 (sequence models for financial forecasting)
        forecast   - (b) predict the d-day return ratios, d = 1..5
        rolling    - (c) predict weighted rolling-average returns (window l)
        turning    - (d) bi-directional buy/pass turning-point detector
        all_part1  - run forecast + rolling + turning and build comparison tables

    Part 2 (transformer-based feedback communication, course bonus)
        comm       - train the interactive TX/RX system over the AWGN channel
        all_part2  - train + SNR / rounds / feedback ablations

    all            - everything above
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Params:
    """All hyper-parameters / settings for a single run."""

    # ---- which experiment -------------------------------------------------
    task: str

    # ---- reproducibility / io / device -----------------------------------
    seed: int
    device: str
    runs_dir: str
    tag: str
    log_interval: int

    # ---- generic optimisation --------------------------------------------
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    optimizer: str          # "adam" | "adamw"
    grad_clip: float
    patience: int           # early-stopping patience (0 = disabled)
    scheduler: str          # "cosine" | "step" | "none"

    # ---- Part 1: data -----------------------------------------------------
    tickers: List[str]
    start: str
    end: str
    train_end: str          # last date (inclusive) of the training split
    val_end: str            # last date (inclusive) of the validation split
    data_dir: str
    synthetic: bool         # force synthetic data (skip yfinance)
    cache: bool             # cache downloaded/synthetic data to disk

    # ---- Part 1: windows / targets ---------------------------------------
    lookback: int           # T  (input window length)
    horizon: int            # D  (number of consecutive d-day returns)
    rolling_window: int     # l  (rolling-average window, task "rolling")
    rolling_weights: str    # "linear" | "exp" | "uniform"
    gamma: float            # buy threshold on gross ratio (task "turning")
    normalize: str          # "anchor" | "zscore"  (window normalisation)

    # ---- Part 1: model ----------------------------------------------------
    model: str              # "lstm" | "gru"
    hidden_size: int
    num_layers: int
    dropout: float
    use_conv_features: bool # learnable 1D-conv (moving-average) front-end
    conv_channels: int
    conv_kernel: int
    bidirectional: bool     # forced True for "turning"

    # ---- Part 2: model / channel -----------------------------------------
    msg_len: int            # number of symbols per message (4)
    alphabet: int           # symbol alphabet size (8)
    rounds: int             # T communication rounds (4)
    sigma2: float           # forward-channel noise variance (0.25)
    d_model: int
    n_head: int
    enc_layers: int
    dec_layers: int
    d_ff: int
    use_feedback: bool      # relay feedback on/off (ablation)
    train_steps: int        # optimisation steps (Part 2 uses on-the-fly data)
    eval_messages: int      # number of messages for evaluation
    snr_sweep_db: List[float]   # SNR points (dB) for the evaluation sweep
    snr_randomize: bool         # train over a range of SNRs (vs fixed sigma2)
    train_snr_min_db: float     # lower end of the training SNR range (dB)
    train_snr_max_db: float     # upper end of the training SNR range (dB)
    ablation_rounds: List[int]  # extra round counts for the rounds ablation

    # ---- derived helpers --------------------------------------------------
    def horizon_labels(self) -> List[str]:
        return [f"d={i + 1}" for i in range(self.horizon)]


def _str2bool(v: str) -> bool:
    return str(v).lower() in {"1", "true", "yes", "y", "t"}


def get_params() -> Params:
    p = argparse.ArgumentParser(
        description="CS515 HW4: sequence modeling for forecasting + feedback comms"
    )

    p.add_argument(
        "--task",
        choices=[
            "forecast", "rolling", "turning", "all_part1",
            "comm", "all_part2", "all",
            "sweep_part1", "sweep_part2",
        ],
        default="forecast",
    )

    # reproducibility / io
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--runs_dir", type=str, default="runs")
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--log_interval", type=int, default=50)

    # optimisation
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--scheduler", choices=["cosine", "step", "none"], default="cosine")

    # Part 1 data
    p.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "JPM"])
    p.add_argument("--start", type=str, default="2020-01-01")
    p.add_argument("--end", type=str, default="2025-12-31")
    p.add_argument("--train_end", type=str, default="2024-07-31")
    p.add_argument("--val_end", type=str, default="2024-12-31")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--synthetic", type=_str2bool, nargs="?", const=True, default=False)
    p.add_argument("--cache", type=_str2bool, nargs="?", const=True, default=True)

    # Part 1 windows / targets
    p.add_argument("--lookback", type=int, default=20)        # T
    p.add_argument("--horizon", type=int, default=5)          # D
    p.add_argument("--rolling_window", type=int, default=3)   # l
    p.add_argument("--rolling_weights", choices=["linear", "exp", "uniform"],
                   default="linear")
    p.add_argument("--gamma", type=float, default=1.1)
    p.add_argument("--normalize", choices=["anchor", "zscore"], default="anchor")

    # Part 1 model
    p.add_argument("--model", choices=["lstm", "gru"], default="lstm")
    p.add_argument("--hidden_size", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--use_conv_features", type=_str2bool, nargs="?", const=True,
                   default=True)
    p.add_argument("--conv_channels", type=int, default=8)
    p.add_argument("--conv_kernel", type=int, default=5)
    p.add_argument("--bidirectional", type=_str2bool, nargs="?", const=True,
                   default=False)

    # Part 2 model / channel
    p.add_argument("--msg_len", type=int, default=4)
    p.add_argument("--alphabet", type=int, default=8)
    p.add_argument("--rounds", type=int, default=4)           # T
    p.add_argument("--sigma2", type=float, default=0.25)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=3)
    p.add_argument("--d_ff", type=int, default=128)
    p.add_argument("--use_feedback", type=_str2bool, nargs="?", const=True,
                   default=True)
    p.add_argument("--train_steps", type=int, default=4000)
    p.add_argument("--eval_messages", type=int, default=20000)
    p.add_argument("--snr_sweep_db", nargs="+", type=float,
                   default=[-4, -2, 0, 2, 4, 6, 8])
    p.add_argument("--snr_randomize", type=_str2bool, nargs="?", const=True,
                   default=True,
                   help="train over a range of SNRs (recommended) instead of "
                        "the single spec sigma2; gives a monotonic SNR curve")
    p.add_argument("--train_snr_min_db", type=float, default=-4.0)
    p.add_argument("--train_snr_max_db", type=float, default=8.0)
    p.add_argument("--ablation_rounds", nargs="*", type=int, default=[6, 8],
                   help="extra T values (beyond --rounds) for the rounds "
                        "ablation, to show the capacity crossover; [] to disable")

    a = p.parse_args()

    return Params(
        task=a.task,
        seed=a.seed,
        device=a.device,
        runs_dir=a.runs_dir,
        tag=a.tag,
        log_interval=a.log_interval,
        epochs=a.epochs,
        batch_size=a.batch_size,
        learning_rate=a.lr,
        weight_decay=a.weight_decay,
        optimizer=a.optimizer,
        grad_clip=a.grad_clip,
        patience=a.patience,
        scheduler=a.scheduler,
        tickers=a.tickers,
        start=a.start,
        end=a.end,
        train_end=a.train_end,
        val_end=a.val_end,
        data_dir=a.data_dir,
        synthetic=a.synthetic,
        cache=a.cache,
        lookback=a.lookback,
        horizon=a.horizon,
        rolling_window=a.rolling_window,
        rolling_weights=a.rolling_weights,
        gamma=a.gamma,
        normalize=a.normalize,
        model=a.model,
        hidden_size=a.hidden_size,
        num_layers=a.num_layers,
        dropout=a.dropout,
        use_conv_features=a.use_conv_features,
        conv_channels=a.conv_channels,
        conv_kernel=a.conv_kernel,
        bidirectional=a.bidirectional,
        msg_len=a.msg_len,
        alphabet=a.alphabet,
        rounds=a.rounds,
        sigma2=a.sigma2,
        d_model=a.d_model,
        n_head=a.n_head,
        enc_layers=a.enc_layers,
        dec_layers=a.dec_layers,
        d_ff=a.d_ff,
        use_feedback=a.use_feedback,
        train_steps=a.train_steps,
        eval_messages=a.eval_messages,
        snr_sweep_db=a.snr_sweep_db,
        snr_randomize=a.snr_randomize,
        train_snr_min_db=a.train_snr_min_db,
        train_snr_max_db=a.train_snr_max_db,
        ablation_rounds=a.ablation_rounds,
    )
