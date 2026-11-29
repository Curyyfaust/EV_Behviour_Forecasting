from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from transformers import PatchTSTConfig, PatchTSTModel


BASELINE_NAMES = ("TCN", "LSTM", "PatchTST")


def ordered_quantiles(raw: torch.Tensor) -> torch.Tensor:
    center = raw[:, :1]
    widths = F.softplus(raw[:, 1:])
    return torch.cat([center - widths[:, :1], center, center + widths[:, 1:]], dim=-1)


class QuantileBaseline(nn.Module):
    def __init__(self, seq_len: int, extra_dim: int) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.extra_dim = extra_dim

    def split_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 2 or x.shape[1] != self.seq_len + self.extra_dim:
            raise ValueError(f"Expected input shape (batch, {self.seq_len + self.extra_dim})")
        return x[:, :self.seq_len].unsqueeze(-1), x[:, self.seq_len:]

    def pretraining_parameters(self) -> list[nn.Parameter]:
        return self.configure_online_adaptation()

    def configure_online_adaptation(self, variant: str | None = None) -> list[nn.Parameter]:
        for parameter in self.parameters():
            parameter.requires_grad = True
        return list(self.parameters())


class CausalConv1d(nn.Module):
    def __init__(self, input_channels: int, output_channels: int,
                 kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = weight_norm(nn.Conv1d(input_channels, output_channels,
                                         kernel_size, dilation=dilation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int,
                 kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            CausalConv1d(input_channels, output_channels, kernel_size, dilation),
            nn.ReLU(), nn.Dropout(dropout),
            CausalConv1d(output_channels, output_channels, kernel_size, dilation),
            nn.ReLU(), nn.Dropout(dropout),
        )
        self.residual = nn.Conv1d(input_channels, output_channels, 1) if input_channels != output_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.convolutions(x) + self.residual(x))


class TCN(QuantileBaseline):
    def __init__(self, seq_len: int = 24, extra_dim: int = 36, hidden: int = 64,
                 levels: int = 3, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__(seq_len, extra_dim)
        if min(levels, kernel_size, hidden) < 1:
            raise ValueError("levels, kernel_size and hidden must be positive")
        self.backbone = nn.Sequential(*[
            TemporalBlock(1 if index == 0 else hidden, hidden, kernel_size,
                          2 ** index, dropout) for index in range(levels)
        ])
        self.head = nn.Sequential(nn.Linear(hidden + extra_dim, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.architecture_config = dict(name="TCN", hidden=hidden, levels=levels,
                                        kernel_size=kernel_size, dropout=dropout)

    def forward(self, x: torch.Tensor, drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        sequence, extra = self.split_input(x)
        hidden = self.backbone(sequence.transpose(1, 2))[:, :, -1]
        return ordered_quantiles(self.head(torch.cat([hidden, extra], dim=-1)))


class LSTM(QuantileBaseline):
    def __init__(self, seq_len: int = 24, extra_dim: int = 36, hidden: int = 64,
                 layers: int = 2, dropout: float = 0.) -> None:
        super().__init__(seq_len, extra_dim)
        self.backbone = nn.LSTM(1, hidden, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.)
        self.head = nn.Sequential(nn.Linear(hidden + extra_dim, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.architecture_config = dict(name="LSTM", hidden=hidden, layers=layers, dropout=dropout)

    def forward(self, x: torch.Tensor, drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        sequence, extra = self.split_input(x)
        hidden, _ = self.backbone(sequence)
        return ordered_quantiles(self.head(torch.cat([hidden[:, -1], extra], dim=-1)))


class PatchTST(QuantileBaseline):
    def __init__(self, seq_len: int = 24, extra_dim: int = 36, hidden: int = 64,
                 patch_length: int = 6, stride: int = 3, d_model: int = 128,
                 layers: int = 3, heads: int = 4, ffn_dim: int = 512,
                 dropout: float = 0.) -> None:
        super().__init__(seq_len, extra_dim)
        if not 1 <= patch_length < seq_len or stride < 1:
            raise ValueError("Require 1 <= patch_length < seq_len and stride >= 1")
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        config = PatchTSTConfig(
            num_input_channels=1, context_length=seq_len, patch_length=patch_length,
            patch_stride=stride, num_hidden_layers=layers, d_model=d_model,
            num_attention_heads=heads, ffn_dim=ffn_dim, scaling="std",
            do_mask_input=False, prediction_length=1,
            attention_dropout=dropout, positional_dropout=dropout,
            path_dropout=dropout, ff_dropout=dropout,
        )
        self.backbone = PatchTSTModel(config)
        patch_count = (seq_len - patch_length) // stride + 1
        if patch_count < 2:
            raise ValueError("PatchTST requires at least two patches for online training")
        self.head = nn.Sequential(nn.Linear(patch_count * d_model + extra_dim, hidden),
                                  nn.GELU(), nn.Linear(hidden, 3))
        self.architecture_config = dict(name="PatchTST", hidden=hidden, patch_length=patch_length,
                                        stride=stride, d_model=d_model, layers=layers,
                                        heads=heads, ffn_dim=ffn_dim, dropout=dropout,
                                        backbone_config=config.to_dict())

    def forward(self, x: torch.Tensor, drift_gate: torch.Tensor | None = None) -> torch.Tensor:
        sequence, extra = self.split_input(x)
        output = self.backbone(past_values=sequence, return_dict=True)
        hidden = output.last_hidden_state.flatten(start_dim=1)
        quantiles = ordered_quantiles(self.head(torch.cat([hidden, extra], dim=-1)))
        return quantiles * output.scale[:, 0, :] + output.loc[:, 0, :]


def build_baseline(name: str, seq_len: int, extra_dim: int, args) -> QuantileBaseline:
    if name == "TCN":
        return TCN(seq_len, extra_dim, args.hidden, args.tcn_levels,
                   args.tcn_kernel_size, args.tcn_dropout)
    if name == "LSTM":
        return LSTM(seq_len, extra_dim, args.hidden, args.lstm_layers)
    if name == "PatchTST":
        return PatchTST(seq_len, extra_dim, args.hidden, args.patch_length, args.patch_stride,
                        args.patch_d_model, args.patch_layers, args.patch_heads, args.patch_ffn_dim)
    raise ValueError(f"Unknown baseline: {name}")
