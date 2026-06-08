"""
Part 2 training loop.

The communication system is trained end-to-end on an effectively infinite
stream of uniformly random messages: each optimisation step samples a fresh
batch, runs the full T-round protocol over the AWGN channel, and minimises
the cross-entropy between the decoder logits and the true symbols (summed over
the four symbol positions). Symbol- and block-error rates and the measured
transmit power are tracked on a held-out validation batch, and the best model
(by validation block-error rate) is checkpointed.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from part2.channel import sample_sigma2
from part2.system import InteractiveCommSystem, error_metrics, random_messages


def _evaluate(system, params, sigma2: float, n_messages: int, device,
              seed: int = 1234) -> Dict[str, float]:
    """Evaluate SER / BLER / BER and measured power on fresh random messages."""
    system.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    bs = min(4096, n_messages)
    done = 0
    all_true, all_pred = [], []
    power_acc, power_n = 0.0, 0
    with torch.no_grad():
        while done < n_messages:
            b = min(bs, n_messages - done)
            msg = torch.randint(0, params.alphabet, (b, params.msg_len),
                                generator=gen, device=device)
            logits, x_signal = system(msg, sigma2)
            pred = logits.argmax(dim=-1)
            all_true.append(msg.cpu().numpy())
            all_pred.append(pred.cpu().numpy())
            # per-round power = mean_b sum_i x^2 ; average over rounds
            power_acc += float((x_signal.pow(2).sum(dim=1)).mean().item()) * b
            power_n += b
            done += b
    true_sym = np.concatenate(all_true)
    pred_sym = np.concatenate(all_pred)
    m = error_metrics(true_sym, pred_sym, params.alphabet)
    m["power_per_round"] = power_acc / max(1, power_n)
    return m


def train_comm_system(
    system: InteractiveCommSystem, params, tracker, device,
    eval_interval: int = 200, val_messages: int = 8192,
) -> Tuple[Dict[str, float], InteractiveCommSystem]:
    """Train one system; returns (summary, best system)."""
    system.to(device)
    # Make sure even short runs evaluate several times.
    eval_interval = max(1, min(eval_interval, params.train_steps // 5 or 1))
    val_messages = min(val_messages, max(1024, params.eval_messages))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        system.parameters(), lr=params.learning_rate, weight_decay=params.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=params.train_steps
    )

    best_bler = math.inf
    best_state = copy.deepcopy(system.state_dict())
    best_step = 0

    per_symbol_power = 1.0 / params.msg_len
    log_snr = (f"random SNR in [{params.train_snr_min_db:.0f}, "
               f"{params.train_snr_max_db:.0f}] dB" if params.snr_randomize
               else f"fixed sigma^2={params.sigma2}")
    tracker.log(f"\n=== Training comm system | rounds={system.rounds} | "
                f"feedback={system.use_feedback} | {log_snr} "
                f"for {params.train_steps} steps "
                f"(eval @ spec sigma^2={params.sigma2}) ===")

    running = 0.0
    for step in range(1, params.train_steps + 1):
        system.train()
        msg = random_messages(params.batch_size, params.msg_len, params.alphabet, device)
        if params.snr_randomize:
            sigma2_b = sample_sigma2(params.batch_size, params.train_snr_min_db,
                                     params.train_snr_max_db, per_symbol_power, device)
        else:
            sigma2_b = params.sigma2
        logits, _ = system(msg, sigma2_b)
        loss = criterion(logits.reshape(-1, params.alphabet), msg.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        if params.grad_clip > 0:
            nn.utils.clip_grad_norm_(system.parameters(), params.grad_clip)
        optimizer.step()
        scheduler.step()
        running += loss.item()

        if step % eval_interval == 0 or step == 1:
            val = _evaluate(system, params, params.sigma2, val_messages, device)
            avg_loss = running / (eval_interval if step != 1 else 1)
            running = 0.0
            lr_now = optimizer.param_groups[0]["lr"]
            tracker.update_history(step, {
                "train_loss": avg_loss,
                "val_ser": val["ser"],
                "val_bler": val["bler"],
                "val_ber": val["ber"],
                "power_per_round": val["power_per_round"],
                "lr": lr_now,
            })
            tracker.log(f"Step {step:5d}/{params.train_steps} | loss {avg_loss:.4f} | "
                        f"SER {val['ser']:.4f} | BLER {val['bler']:.4f} | "
                        f"BER {val['ber']:.4f} | P/round {val['power_per_round']:.3f} | "
                        f"lr {lr_now:.2e}")

            if val["bler"] < best_bler - 1e-6:
                best_bler = val["bler"]
                best_state = copy.deepcopy(system.state_dict())
                best_step = step
                tracker.save_checkpoint(
                    {"model": best_state, "step": step, "val_bler": best_bler}, "best.pth"
                )
            tracker.save_checkpoint({"model": system.state_dict(), "step": step}, "last.pth")

    system.load_state_dict(best_state)
    tracker.log(f"Best val BLER {best_bler:.4f} at step {best_step}.")
    return {"best_val_bler": best_bler, "best_step": best_step}, system
