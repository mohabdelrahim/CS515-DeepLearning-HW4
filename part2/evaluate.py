"""
Part 2 evaluation and figure generation.

For a trained communication system this module produces:

* an **SNR sweep** comparing the learned scheme against the uncoded 8-PAM
  repetition baseline over a range of per-symbol SNRs (SER / BLER / BER curves);
* a **symbol confusion matrix** at the training operating point; and
* a measured **transmit-power** check confirming the per-round constraint.

The cross-model ablations (rounds, feedback on/off) are orchestrated in
run_part2.py; the helpers here operate on a single trained system.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from part2.channel import snr_db_to_sigma2
from part2.system import error_metrics, uncoded_repetition_baseline
from part2.train import _evaluate
from utils import PALETTE, _save, plot_confusion_matrix, save_table

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import torch  # noqa: E402


def snr_sweep(system, params, tracker, device, n_messages: int = None) -> pd.DataFrame:
    """Evaluate the system and the uncoded baseline across the SNR sweep."""
    n_messages = n_messages or params.eval_messages
    per_symbol_power = 1.0 / params.msg_len
    rng = np.random.default_rng(params.seed)

    rows = []
    for snr_db in params.snr_sweep_db:
        sigma2 = snr_db_to_sigma2(snr_db, per_symbol_power)
        m = _evaluate(system, params, sigma2, n_messages, device)

        # baseline on the same number of messages / same SNR
        msg = rng.integers(0, params.alphabet, size=(n_messages, params.msg_len))
        base = uncoded_repetition_baseline(
            msg, params.alphabet, params.msg_len, system.rounds, sigma2, rng
        )
        rows.append({
            "snr_db": snr_db, "sigma2": sigma2,
            "ser": m["ser"], "bler": m["bler"], "ber": m["ber"],
            "base_ser": base["ser"], "base_bler": base["bler"], "base_ber": base["ber"],
            "power_per_round": m["power_per_round"],
        })
        tracker.log(f"  SNR {snr_db:+.0f} dB (sigma^2={sigma2:.3f}) | "
                    f"learned SER {m['ser']:.4f} BLER {m['bler']:.4f} | "
                    f"uncoded SER {base['ser']:.4f} BLER {base['bler']:.4f}")

    df = pd.DataFrame(rows)
    save_table(df, tracker.dir + "/snr_sweep.csv")

    # ---- SER / BLER / BER vs SNR (learned vs uncoded) ---------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, key, base_key, name in [
        (axes[0], "ser", "base_ser", "SER"),
        (axes[1], "bler", "base_bler", "BLER"),
        (axes[2], "ber", "base_ber", "BER"),
    ]:
        ax.semilogy(df["snr_db"], np.clip(df[key], 1e-6, 1), "-o",
                    color=PALETTE[0], linewidth=2, label="learned (transformer)")
        ax.semilogy(df["snr_db"], np.clip(df[base_key], 1e-6, 1), "--s",
                    color=PALETTE[1], linewidth=2, label="uncoded 8-PAM repetition")
        ax.set_xlabel("per-symbol SNR (dB)")
        ax.set_ylabel(name)
        ax.set_title(f"{name} vs SNR")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle(f"Performance vs SNR (rounds={system.rounds}, "
                 f"feedback={system.use_feedback})", y=1.03, fontweight="bold")
    _save(fig, tracker.plot_path("snr_sweep"))
    return df


def confusion_at_training_snr(system, params, tracker, device,
                              n_messages: int = None) -> Dict[str, float]:
    """Symbol-level confusion matrix + headline metrics at the training SNR."""
    n_messages = n_messages or min(20000, params.eval_messages)
    system.eval()
    gen = torch.Generator(device=device).manual_seed(7)
    msg = torch.randint(0, params.alphabet, (n_messages, params.msg_len),
                        generator=gen, device=device)
    with torch.no_grad():
        logits, x_signal = system(msg, params.sigma2)
        pred = logits.argmax(dim=-1)
    true_sym = msg.cpu().numpy()
    pred_sym = pred.cpu().numpy()

    np.savez_compressed(tracker.array_path("eval_predictions"),
                        true=true_sym, pred=pred_sym)

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(true_sym.reshape(-1), pred_sym.reshape(-1),
                          labels=list(range(params.alphabet)))
    plot_confusion_matrix(
        cm, [str(i + 1) for i in range(params.alphabet)],
        tracker.plot_path("symbol_confusion"),
        title=f"Symbol confusion @ {params.sigma2:.2f} noise var",
    )

    m = error_metrics(true_sym, pred_sym, params.alphabet)
    m["power_per_round"] = float((x_signal.pow(2).sum(dim=1)).mean().item())
    tracker.log(f"\nAt training SNR: SER {m['ser']:.4f} | BLER {m['bler']:.4f} | "
                f"BER {m['ber']:.4f} | power/round {m['power_per_round']:.3f}")
    return m
