"""
Part 1 sequence models.

Three architectures are provided:

* StockLSTM  - stacked LSTM -> dropout -> fully-connected head producing
  D return predictions per stock (tasks forecast and rolling).
* StockGRU   - identical design built on GRU cells.
* TurningPointClassifier - a *bi-directional* LSTM/GRU encoder feeding a
  classification head that outputs a single buy/pass logit (task turning).

An optional ConvFeatureExtractor implements the auxiliary-feature idea from
the assignment footnote: a 1D convolution over time acts as a bank of learnable
moving-average / smoothing filters whose outputs are concatenated to the raw
OHLC features before the recurrent layers.

For reference, the gated recurrences these modules rely on are:

    LSTM:  f_t = sigma(W_f[h_{t-1}, x_t] + b_f)
           i_t = sigma(W_i[h_{t-1}, x_t] + b_i)
           c~_t = tanh(W_c[h_{t-1}, x_t] + b_c)
           c_t = f_t (*) c_{t-1} + i_t (*) c~_t
           o_t = sigma(W_o[h_{t-1}, x_t] + b_o)
           h_t = o_t (*) tanh(c_t)

    GRU:   z_t = sigma(W_z[h_{t-1}, x_t] + b_z)
           r_t = sigma(W_r[h_{t-1}, x_t] + b_r)
           h~_t = tanh(W_h[r_t (*) h_{t-1}, x_t] + b_h)
           h_t = (1 - z_t) (*) h_{t-1} + z_t (*) h~_t
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvFeatureExtractor(nn.Module):
    """Learnable 1D-conv feature bank applied over the time axis.

    Input  : (B, T, F)
    Output : (B, T, F + conv_channels)   - raw features are kept and the
             convolutional features are concatenated (padding keeps T).
    """

    def __init__(self, in_features: int, conv_channels: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(
            in_features, conv_channels, kernel_size=kernel_size, padding=padding
        )
        self.act = nn.GELU()
        self.out_features = in_features + conv_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, F) -> (B, F, T) for Conv1d, then back.
        z = self.conv(x.transpose(1, 2))
        z = self.act(z).transpose(1, 2)            # (B, T, C)
        z = z[:, : x.size(1), :]                   # guard against odd kernels
        return torch.cat([x, z], dim=-1)


class _RecurrentRegressor(nn.Module):
    """Shared backbone for StockLSTM / StockGRU regression models."""

    def __init__(
        self,
        rnn_type: str,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        output_size: int,
        use_conv_features: bool,
        conv_channels: int,
        conv_kernel: int,
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()

        self.conv = (
            ConvFeatureExtractor(input_size, conv_channels, conv_kernel)
            if use_conv_features
            else None
        )
        rnn_in = self.conv.out_features if self.conv is not None else input_size

        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=rnn_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:
            x = self.conv(x)
        out, _ = self.rnn(x)               # (B, T, H)
        last = out[:, -1, :]               # representation at anchor day t
        return self.head(last)             # (B, output_size)


class StockLSTM(_RecurrentRegressor):
    """Stacked-LSTM forecaster: (B, T, F) -> (B, D) return predictions."""

    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 5,
        use_conv_features: bool = True,
        conv_channels: int = 8,
        conv_kernel: int = 5,
    ):
        super().__init__(
            "lstm", input_size, hidden_size, num_layers, dropout,
            output_size, use_conv_features, conv_channels, conv_kernel,
        )


class StockGRU(_RecurrentRegressor):
    """Stacked-GRU forecaster: (B, T, F) -> (B, D) return predictions."""

    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 5,
        use_conv_features: bool = True,
        conv_channels: int = 8,
        conv_kernel: int = 5,
    ):
        super().__init__(
            "gru", input_size, hidden_size, num_layers, dropout,
            output_size, use_conv_features, conv_channels, conv_kernel,
        )


class TurningPointClassifier(nn.Module):
    """Bi-directional LSTM/GRU buy/pass detector.

    Forward and backward final hidden states are concatenated and passed to a
    small MLP that outputs a single logit. Use with BCEWithLogitsLoss.
    """

    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = "lstm",
        use_conv_features: bool = True,
        conv_channels: int = 8,
        conv_kernel: int = 5,
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()

        self.conv = (
            ConvFeatureExtractor(input_size, conv_channels, conv_kernel)
            if use_conv_features
            else None
        )
        rnn_in = self.conv.out_features if self.conv is not None else input_size

        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=rnn_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,                       # required by the task
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_size),            # forward + backward
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:
            x = self.conv(x)
        out, _ = self.rnn(x)                          # (B, T, 2H)
        # Concatenate the last forward step and the first backward step,
        # which together summarise the whole sequence in both directions.
        h = out.size(-1) // 2
        forward_last = out[:, -1, :h]
        backward_first = out[:, 0, h:]
        rep = torch.cat([forward_last, backward_first], dim=-1)
        return self.head(rep).squeeze(-1)             # (B,) logits


def build_part1_model(params, output_size: int, classifier: bool):
    """Factory that maps params to the appropriate Part 1 model."""
    common = dict(
        input_size=len(["Open", "High", "Low", "Close"]),
        hidden_size=params.hidden_size,
        num_layers=params.num_layers,
        dropout=params.dropout,
        use_conv_features=params.use_conv_features,
        conv_channels=params.conv_channels,
        conv_kernel=params.conv_kernel,
    )
    if classifier:
        return TurningPointClassifier(rnn_type=params.model, **common)
    if params.model == "gru":
        return StockGRU(output_size=output_size, **common)
    return StockLSTM(output_size=output_size, **common)
