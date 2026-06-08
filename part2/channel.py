"""
Part 2 channel utilities.

Implements the two channels of the interactive communication system:

* the **forward** channel, an additive white Gaussian noise (AWGN) link
  y = x + eps with eps ~ N(0, sigma^2 I); and
* the **feedback** channel, which is noiseless and simply *relays* the noisy
  received symbols back to the transmitter (Hint 1 - no neural network).

It also provides the per-round average-power normalisation that enforces the
constraint E||x^(t)||^2 <= 1. The four coded symbols emitted each round share
a unit power budget, so each symbol carries power 1/msg_len; with the
default sigma^2 = 0.25 and msg_len = 4 this is an operating point of
SNR = (1/4)/0.25 = 1 (0 dB) per symbol per round.
"""

from __future__ import annotations

import math

import torch


class PowerNormalizer(torch.nn.Module):
    """Normalise a round's coded symbols to satisfy E||x^(t)||^2 <= 1.

    Each of the msg_len symbol streams is standardised to zero mean and unit
    variance *across the current batch* and then scaled by sqrt(1/msg_len) so
    that the expected total power of the 4-symbol vector equals 1 (the per-round
    budget is shared equally among the symbols). The statistics are computed on
    the batch in both training and evaluation, which makes the power constraint
    hold exactly for every forward pass; evaluation always uses large batches of
    i.i.d. messages, so this is well defined and is the standard convention in
    the deep-learning feedback-coding literature.
    """

    def __init__(self, msg_len: int):
        super().__init__()
        self.msg_len = msg_len
        self.per_symbol_power = 1.0 / msg_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, msg_len) coded symbols for one round.
        mean = x.mean(dim=0, keepdim=True)
        var = x.var(dim=0, unbiased=False, keepdim=True) + 1e-6
        x = (x - mean) / torch.sqrt(var)
        return x * math.sqrt(self.per_symbol_power)


def awgn(x: torch.Tensor, sigma2) -> torch.Tensor:
    """Pass x through an AWGN forward channel: y = x + N(0, sigma^2).

    sigma2 may be a Python float (same noise for the whole batch) or a
    per-sample tensor of shape (B,) / (B, 1) (used for SNR randomisation
    during training); it is broadcast over the symbol dimension.
    """
    if torch.is_tensor(sigma2):
        std = torch.sqrt(sigma2.to(x.device)).reshape(-1, *([1] * (x.dim() - 1)))
    else:
        std = math.sqrt(sigma2)
    return x + torch.randn_like(x) * std


def sample_sigma2(batch: int, snr_min_db: float, snr_max_db: float,
                  per_symbol_power: float, device) -> torch.Tensor:
    """Sample one noise variance per message from a uniform SNR (dB) range.

    Training over a range of SNRs (rather than the single spec operating point)
    is what makes the learned code generalise: it produces a clean, monotonic
    SER/BLER-vs-SNR curve and lets the transmitter discover how to exploit the
    feedback at the SNRs where it is informative.
    """
    snr_db = torch.empty(batch, device=device).uniform_(snr_min_db, snr_max_db)
    snr_lin = 10.0 ** (snr_db / 10.0)
    return per_symbol_power / snr_lin


def relay_feedback(y: torch.Tensor) -> torch.Tensor:
    """Noiseless relay feedback: the feedback *is* the received signal.

    The feedback link carries no learnable parameters, but the tensor is not
    detached: the transmitter's use of the feedback at later rounds is part of
    the end-to-end differentiable computation graph, so gradients flow through
    the unrolled rounds during training.
    """
    return y


def snr_db_to_sigma2(snr_db: float, per_symbol_power: float) -> float:
    """Convert a per-symbol SNR (dB) to the noise variance sigma^2."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    return per_symbol_power / snr_lin


def sigma2_to_snr_db(sigma2: float, per_symbol_power: float) -> float:
    """Convert a noise variance sigma^2 to the per-symbol SNR (dB)."""
    return 10.0 * math.log10(per_symbol_power / sigma2)
