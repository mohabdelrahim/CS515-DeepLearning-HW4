"""
Part 2 transformer models for the interactive feedback communication system.

The system represents a message as a length-msg_len sequence (one position
per symbol). Both the transmitter (TX) encoder and the receiver (RX) decoder are
transformers that attend across the symbol positions, letting the symbols
coordinate their use of the shared power budget.

Architecture (following the assignment exactly, Hints 1-3):

    raw features --(MLP pre-process)--> Z^(t) in R^{msg_len x d_model}
    H^(0) = Z^(t) + PE
    H^(l) = LayerNorm( H^(l-1) + MultiHead(H^(l-1), H^(l-1), H^(l-1)) )
    H^(l) = LayerNorm( H^(l) + FFN(H^(l)) )
    coded symbol / logits = MLP post-process( H^(L) )

* TXEncoder  : runs every round; emits 4 coded symbols, power-normalised.
* RXDecoder  : runs once at the end; emits 8-way logits per symbol.

The TX raw features per position i at round t are the concatenation of
the (one-hot) original symbol, the position's own history of transmitted coded
symbols, the history of relayed (noisy) feedback, and a one-hot round index --
all zero-padded to a fixed width so the input size is constant across rounds.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Classic fixed sinusoidal positional encoding of shape (seq_len, d_model)."""

    def __init__(self, seq_len: int, d_model: int):
        super().__init__()
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, seq_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerBlock(nn.Module):
    """One standard (post-norm) transformer block matching the spec equations.

        H = LayerNorm( H + MultiHead(H, H, H) )
        H = LayerNorm( H + FFN(H) )
    """

    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + self.dropout(attn_out))      # eq. (2)
        h = self.norm2(h + self.dropout(self.ffn(h)))   # eq. (3)
        return h


class _TransformerStack(nn.Module):
    """PE + a stack of TransformerBlock layers (shared by TX and RX)."""

    def __init__(self, seq_len, d_model, n_head, d_ff, n_layers, dropout=0.0):
        super().__init__()
        self.pos = SinusoidalPositionalEncoding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_head, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.pos(z)                       # H^(0) = Z + PE   (eq. 1)
        for blk in self.blocks:
            h = blk(h)
        return h


class TXEncoder(nn.Module):
    """Transformer transmitter.

    Maps, for every symbol position, the raw per-round features to a single
    coded symbol. The four coded symbols of a round are returned *before* power
    normalisation (the system applies the PowerNormalizer).
    """

    def __init__(
        self,
        msg_len: int,
        alphabet: int,
        rounds: int,
        d_model: int,
        n_head: int,
        n_layers: int,
        d_ff: int,
        use_feedback: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.msg_len = msg_len
        self.alphabet = alphabet
        self.rounds = rounds
        self.use_feedback = use_feedback

        # raw feature width per position (all zero-padded to fixed size):
        #   one-hot symbol (alphabet) + coded-symbol history (rounds)
        #   + feedback history (rounds, optional) + one-hot round (rounds)
        fb = rounds if use_feedback else 0
        self.raw_dim = alphabet + rounds + fb + rounds

        # MLP pre-processing -> d_model  (Hint 3, "before")
        self.pre = nn.Sequential(
            nn.Linear(self.raw_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.transformer = _TransformerStack(
            msg_len, d_model, n_head, d_ff, n_layers, dropout
        )
        # MLP post-processing -> one coded scalar per symbol (Hint 3, "after")
        self.post = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        symbol_onehot: torch.Tensor,   # (B, msg_len, alphabet)
        x_hist: torch.Tensor,          # (B, msg_len, rounds)
        y_hist: torch.Tensor,          # (B, msg_len, rounds)
        round_onehot: torch.Tensor,    # (B, msg_len, rounds)
    ) -> torch.Tensor:
        parts = [symbol_onehot, x_hist]
        if self.use_feedback:
            parts.append(y_hist)
        parts.append(round_onehot)
        raw = torch.cat(parts, dim=-1)              # (B, msg_len, raw_dim)

        z = self.pre(raw)                           # (B, msg_len, d_model)
        h = self.transformer(z)                     # (B, msg_len, d_model)
        x = self.post(h).squeeze(-1)                # (B, msg_len)
        return x


class RXDecoder(nn.Module):
    """Transformer receiver, executed once after all rounds are collected.

    Consumes the per-position stack of rounds noisy observations and outputs
    alphabet logits per symbol position.
    """

    def __init__(
        self,
        msg_len: int,
        alphabet: int,
        rounds: int,
        d_model: int,
        n_head: int,
        n_layers: int,
        d_ff: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.msg_len = msg_len
        self.alphabet = alphabet
        self.rounds = rounds

        self.pre = nn.Sequential(
            nn.Linear(rounds, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.transformer = _TransformerStack(
            msg_len, d_model, n_head, d_ff, n_layers, dropout
        )
        self.post = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, alphabet),
        )

    def forward(self, y_hist: torch.Tensor) -> torch.Tensor:
        # y_hist: (B, msg_len, rounds) -> logits (B, msg_len, alphabet)
        z = self.pre(y_hist)
        h = self.transformer(z)
        return self.post(h)
