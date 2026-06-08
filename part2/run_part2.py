"""
Part 2 orchestration.

Exposes run_part2(params) which dispatches on params.task:

* comm      - train the interactive transformer TX/RX system once (at the
  configured rounds / feedback setting) and run the full SNR-sweep evaluation,
  confusion matrix, and power check;
* all_part2 - train the main system, then two ablations:
    - **feedback on/off** (does the noiseless relay help?), and
    - **number of rounds** T in {1,2,3,4} (does more interaction help?),
  and write cross-experiment comparison tables and summary plots.

Each individual training gets its own tracked run directory; all_part2
additionally writes a summary directory with comparison tables and plots.
"""

from __future__ import annotations

import copy
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from experiment import ExperimentTracker
from parameters import Params
from part2.evaluate import confusion_at_training_snr, snr_sweep
from part2.system import InteractiveCommSystem
from part2.train import train_comm_system
from utils import PALETTE, _save, count_parameters, human_count, plot_training_curves, save_table, set_seed, get_device

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _log_params(system, tracker) -> Dict[str, int]:
    total, trainable = count_parameters(system)
    tx_total, _ = count_parameters(system.tx)
    rx_total, _ = count_parameters(system.rx)
    tracker.log(f"Model parameters: {human_count(total)} total "
                f"({human_count(trainable)} trainable) | "
                f"TX {human_count(tx_total)} | RX {human_count(rx_total)}")
    return {"params_total": total, "params_trainable": trainable,
            "params_tx": tx_total, "params_rx": rx_total}


def run_single_comm(
    params: Params, use_feedback: bool, rounds: int, tag: str,
    task: str = "comm", do_sweep: bool = True,
) -> Tuple[Dict, List[Dict], pd.DataFrame]:
    """Train + evaluate one communication system; returns (summary, history, sweep_df)."""
    set_seed(params.seed)
    device = get_device(params.device)
    tracker = ExperimentTracker("part2", task, tag=tag, base_dir=params.runs_dir, config=params)
    tracker.log(f"Device: {device}")

    system = InteractiveCommSystem(params, use_feedback=use_feedback, rounds=rounds)
    comp = _log_params(system, tracker)

    train_summary, system = train_comm_system(system, params, tracker, device)

    plot_training_curves(
        tracker.history,
        [("train_loss", "val_bler", "BLER / loss"),
         ("train_loss", "val_ser", "SER"),
         ("train_loss", "val_ber", "BER")],
        tracker.plot_path("training_curves"),
        title=f"comm (T={rounds}, fb={use_feedback}) training dynamics",
    )

    eval_summary = confusion_at_training_snr(system, params, tracker, device)
    sweep_df = snr_sweep(system, params, tracker, device) if do_sweep else pd.DataFrame()

    summary = {**comp, **train_summary,
               "train_snr_ser": eval_summary["ser"],
               "train_snr_bler": eval_summary["bler"],
               "train_snr_ber": eval_summary["ber"],
               "power_per_round": eval_summary["power_per_round"],
               "rounds": rounds, "feedback": use_feedback}
    tracker.finalize(summary)
    return summary, tracker.history, sweep_df


def run_part2(params: Params) -> None:
    if params.task == "comm":
        run_single_comm(params, params.use_feedback, params.rounds,
                        tag=params.tag or f"T{params.rounds}_fb{int(params.use_feedback)}")
        return

    # ----- all_part2: main system + ablations ------------------------------
    summary_dir = os.path.join(params.runs_dir, "part2", "_summary")
    os.makedirs(summary_dir, exist_ok=True)

    # main system: feedback ON, full rounds
    main_sum, main_hist, main_sweep = run_single_comm(
        params, use_feedback=True, rounds=params.rounds, tag="main_fb_on"
    )

    # feedback ablation: feedback OFF, same rounds
    nofb_sum, nofb_hist, nofb_sweep = run_single_comm(
        params, use_feedback=False, rounds=params.rounds, tag="ablation_fb_off"
    )

    # ----- feedback comparison table + combined BLER-vs-SNR plot -----------
    fb_rows = [
        {"system": "feedback ON", **_pick(main_sum)},
        {"system": "feedback OFF", **_pick(nofb_sum)},
    ]
    save_table(pd.DataFrame(fb_rows), os.path.join(summary_dir, "feedback_comparison.csv"))

    if not main_sweep.empty and not nofb_sweep.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.semilogy(main_sweep["snr_db"], np.clip(main_sweep["bler"], 1e-6, 1), "-o",
                    color=PALETTE[0], linewidth=2, label="feedback ON")
        ax.semilogy(nofb_sweep["snr_db"], np.clip(nofb_sweep["bler"], 1e-6, 1), "-s",
                    color=PALETTE[2], linewidth=2, label="feedback OFF")
        ax.semilogy(main_sweep["snr_db"], np.clip(main_sweep["base_bler"], 1e-6, 1), "--^",
                    color=PALETTE[1], linewidth=2, label="uncoded baseline")
        ax.set_xlabel("per-symbol SNR (dB)")
        ax.set_ylabel("BLER")
        ax.set_title("Block-error rate vs SNR: effect of feedback")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        _save(fig, os.path.join(summary_dir, "bler_vs_snr_feedback.png"))

    # ----- rounds ablation: T = 1..rounds plus extra crossover points -------
    # Going past the capacity crossover (T >= 6 at sigma^2=0.25) shows the
    # error collapse predicted by the 2T-bit capacity argument.
    rounds_rows = []
    bler_by_T = {}
    ablation_Ts = sorted(set(range(1, params.rounds + 1)) | set(params.ablation_rounds))
    for T in ablation_Ts:
        if T == params.rounds:
            s = main_sum  # reuse the main run
        else:
            s, _, _ = run_single_comm(
                params, use_feedback=True, rounds=T, tag=f"rounds_T{T}", do_sweep=False
            )
        rounds_rows.append({
            "rounds": T, "params": s["params_total"],
            "SER": s["train_snr_ser"], "BLER": s["train_snr_bler"],
            "BER": s["train_snr_ber"],
        })
        bler_by_T[T] = s["train_snr_bler"]
    save_table(pd.DataFrame(rounds_rows), os.path.join(summary_dir, "rounds_ablation.csv"))

    Ts = sorted(bler_by_T)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(Ts, [bler_by_T[t] for t in Ts], "-o", color=PALETTE[0], linewidth=2)
    # mark the capacity crossover: message_bits / (msg_len * capacity_per_use)
    import math as _math
    per_sym_p = 1.0 / params.msg_len
    cap_per_use = 0.5 * _math.log2(1 + per_sym_p / params.sigma2)
    msg_bits = params.msg_len * _math.log2(params.alphabet)
    T_star = msg_bits / (params.msg_len * cap_per_use)
    ax.axvline(T_star, color=PALETTE[3], linestyle="--", linewidth=1.5,
               label=f"capacity crossover T*≈{T_star:.1f}")
    ax.set_yscale("log")
    ax.set_xlabel("number of communication rounds T")
    ax.set_ylabel("BLER @ spec SNR (sigma^2=0.25)")
    ax.set_title("Rounds vs block-error rate: capacity crossover")
    ax.set_xticks(Ts)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, os.path.join(summary_dir, "bler_vs_rounds.png"))

    print(f"\nPart 2 summary tables written to {summary_dir}")


def _pick(summary: Dict) -> Dict:
    return {
        "params": summary["params_total"],
        "SER": summary["train_snr_ser"],
        "BLER": summary["train_snr_bler"],
        "BER": summary["train_snr_ber"],
        "power_per_round": summary["power_per_round"],
        "best_step": summary["best_step"],
    }
