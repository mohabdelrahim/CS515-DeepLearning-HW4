"""
Part 2 system orchestration.

InteractiveCommSystem ties the transmitter, AWGN forward channel, noiseless
relay feedback, and the receiver into the T-round protocol:

    for t = 1..T:
        x^(t) = PowerNorm( TXEncoder(symbol, x_hist<t, y_hist<t, round=t) )
        y^(t) = x^(t) + N(0, sigma^2)            # forward channel
        f^(t) = y^(t)                            # noiseless relay feedback
    m_hat = RXDecoder( [y^(1), ..., y^(T)] )     # decoder runs once, at the end

The transmitter is invoked every round; the decoder only after all rounds are
collected. The histories are assembled functionally (no in-place
writes) so gradients flow cleanly through the unrolled rounds.

Also provides uncoded_repetition_baseline, a classic no-feedback
reference: each symbol is sent as an 8-PAM level, repeated for T rounds at
the same per-symbol power budget, and decoded by averaging the noisy copies
(maximum-ratio combining) followed by nearest-level detection.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from part2.channel import PowerNormalizer, awgn, relay_feedback
from part2.models import RXDecoder, TXEncoder


class InteractiveCommSystem(nn.Module):
    """End-to-end transformer TX/RX system over an AWGN-with-feedback channel."""

    def __init__(self, params, use_feedback: Optional[bool] = None,
                 rounds: Optional[int] = None):
        super().__init__()
        self.msg_len = params.msg_len
        self.alphabet = params.alphabet
        self.rounds = rounds if rounds is not None else params.rounds
        self.use_feedback = params.use_feedback if use_feedback is None else use_feedback

        self.tx = TXEncoder(
            msg_len=self.msg_len, alphabet=self.alphabet, rounds=self.rounds,
            d_model=params.d_model, n_head=params.n_head, n_layers=params.enc_layers,
            d_ff=params.d_ff, use_feedback=self.use_feedback,
        )
        self.power_norm = PowerNormalizer(self.msg_len)
        self.rx = RXDecoder(
            msg_len=self.msg_len, alphabet=self.alphabet, rounds=self.rounds,
            d_model=params.d_model, n_head=params.n_head, n_layers=params.dec_layers,
            d_ff=params.d_ff,
        )

    def forward(
        self, messages: torch.Tensor, sigma2: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the protocol.

        Args:
            messages: (B, msg_len) integer symbols in [0, alphabet).
            sigma2:   forward-channel noise variance for this run.

        Returns:
            logits   : (B, msg_len, alphabet) decoder logits.
            x_signal : (B, msg_len, rounds) transmitted coded symbols (for power
                       diagnostics).
        """
        B = messages.size(0)
        device = messages.device
        sym_onehot = F.one_hot(messages, num_classes=self.alphabet).float()

        x_list = []
        y_list = []
        for t in range(self.rounds):
            # histories of rounds < t, zero-padded to the fixed width rounds
            x_hist = self._stack_pad(x_list, B, device)
            y_hist = self._stack_pad(y_list, B, device)
            round_oh = torch.zeros(B, self.msg_len, self.rounds, device=device)
            round_oh[:, :, t] = 1.0

            x_raw = self.tx(sym_onehot, x_hist, y_hist, round_oh)  # (B, msg_len)
            x_t = self.power_norm(x_raw)
            x_list.append(x_t)

            y_t = awgn(x_t, sigma2)
            y_list.append(relay_feedback(y_t))

        y_hist_full = torch.stack(y_list, dim=2)        # (B, msg_len, rounds)
        x_signal = torch.stack(x_list, dim=2)           # (B, msg_len, rounds)
        logits = self.rx(y_hist_full)                   # (B, msg_len, alphabet)
        return logits, x_signal

    def _stack_pad(self, tensor_list, B: int, device) -> torch.Tensor:
        """Stack a list of (B, msg_len) tensors over rounds, right-pad to rounds."""
        if len(tensor_list) == 0:
            return torch.zeros(B, self.msg_len, self.rounds, device=device)
        stacked = torch.stack(tensor_list, dim=2)       # (B, msg_len, k)
        k = stacked.size(2)
        if k < self.rounds:
            stacked = F.pad(stacked, (0, self.rounds - k))
        return stacked


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _symbols_to_bits(sym: np.ndarray, n_bits: int) -> np.ndarray:
    """Map integer symbols to their n_bits natural-binary representation."""
    bits = ((sym[..., None] >> np.arange(n_bits - 1, -1, -1)) & 1)
    return bits


def error_metrics(true_sym: np.ndarray, pred_sym: np.ndarray, alphabet: int) -> Dict[str, float]:
    """Compute symbol-, block-, and bit-error rates.

    Args:
        true_sym / pred_sym: (B, msg_len) integer arrays.
    """
    n_bits = int(np.ceil(np.log2(alphabet)))
    symbol_err = (true_sym != pred_sym)
    ser = float(symbol_err.mean())
    bler = float(symbol_err.any(axis=1).mean())
    tb = _symbols_to_bits(true_sym, n_bits)
    pb = _symbols_to_bits(pred_sym, n_bits)
    ber = float((tb != pb).mean())
    return {"ser": ser, "bler": bler, "ber": ber}


# --------------------------------------------------------------------------- #
# Classical baseline: uncoded 8-PAM repetition (no feedback)
# --------------------------------------------------------------------------- #
def uncoded_repetition_baseline(
    messages: np.ndarray, alphabet: int, msg_len: int, rounds: int, sigma2: float,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """No-feedback reference at the same per-symbol power budget.

    Each symbol is mapped to an equi-spaced PAM amplitude, transmitted rounds
    times (each at power 1/msg_len), and decoded by averaging the noisy
    copies (MRC for AWGN) followed by nearest-level detection.
    """
    levels = np.arange(alphabet) * 2 - (alphabet - 1)        # {-7,-5,...,5,7}
    avg_power = float(np.mean(levels ** 2))
    scale = np.sqrt((1.0 / msg_len) / avg_power)             # match power budget
    amp = levels * scale                                     # transmit amplitudes

    tx_amp = amp[messages]                                   # (B, msg_len)
    # average of rounds i.i.d. noisy copies -> noise variance sigma2 / rounds
    noise = rng.normal(0.0, np.sqrt(sigma2 / rounds), size=tx_amp.shape)
    rx = tx_amp + noise
    # nearest-level detection
    pred = np.argmin(np.abs(rx[..., None] - amp[None, None, :]), axis=-1)
    return error_metrics(messages, pred, alphabet)


def random_messages(batch: int, msg_len: int, alphabet: int, device) -> torch.Tensor:
    """Sample a batch of uniform random messages in [0, alphabet)."""
    return torch.randint(0, alphabet, (batch, msg_len), device=device)
