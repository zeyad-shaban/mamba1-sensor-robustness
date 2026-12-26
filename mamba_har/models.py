"""Comparison architectures for raw 9-channel UCI HAR windows.

All baselines consume the same (B, L=128, C=9) standardized tensor as Mamba-1
and use the same classification head convention: temporal mean pooling,
dropout, linear layer to 6 classes.  Hidden widths were selected to place the
models in a comparable (roughly 55K-85K parameter) budget without per-model
architecture search on the test set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .mamba1 import MambaModel


# ---------------------------------------------------------------------------
# GRU
# ---------------------------------------------------------------------------
class GRUClassifier(nn.Module):
    def __init__(
        self,
        n_channels: int = 9,
        hidden_size: int = 96,
        n_layers: int = 2,
        n_classes: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)  # (B, L, H)
        return self.head(self.dropout(h.mean(dim=1)))


# ---------------------------------------------------------------------------
# TCN (causal dilated temporal convolutions, Bai et al. 2018 style)
# ---------------------------------------------------------------------------
class _CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal: pad only on the left of the time axis.
        return self.conv(F.pad(x, (self.padding, 0)))


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = _CausalConv1d(channels, channels, kernel_size, dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.conv2 = _CausalConv1d(channels, channels, kernel_size, dilation)
        self.norm2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(F.gelu(self.norm1(self.conv1(x))))
        h = self.dropout(F.gelu(self.norm2(self.conv2(h))))
        return x + h


class TCNClassifier(nn.Module):
    """5-block causal TCN with dilations 1,2,4,8,16 (receptive field 125)."""

    def __init__(
        self,
        n_channels: int = 9,
        channels: int = 48,
        dilation_base: int = 2,
        n_blocks: int = 5,
        kernel_size: int = 3,
        n_classes: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.stem = nn.Conv1d(n_channels, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                _TCNBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation_base**i,
                    dropout=dropout,
                )
                for i in range(n_blocks)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))  # (B, C, L)
        for block in self.blocks:
            h = block(h)
        return self.head(self.dropout(h.mean(dim=-1)))


# ---------------------------------------------------------------------------
# Transformer encoder
# ---------------------------------------------------------------------------
class TransformerClassifier(nn.Module):
    def __init__(
        self,
        n_channels: int = 9,
        d_model: int = 48,
        nhead: int = 4,
        n_layers: int = 3,
        dim_feedforward: int = 96,
        max_len: int = 128,
        n_classes: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.max_len:
            raise ValueError(f"sequence length {x.shape[1]} exceeds max_len={self.max_len}")
        h = self.input_proj(x) + self.pos_embed[:, : x.shape[1]]
        h = self.norm(self.encoder(h))
        return self.head(self.dropout(h.mean(dim=1)))


# ---------------------------------------------------------------------------
# Registry / config helpers
# ---------------------------------------------------------------------------
MODEL_NAMES = ("mamba1", "gru", "tcn", "transformer")

DEFAULT_MODEL_CONFIGS: dict[str, dict] = {
    "mamba1": dict(
        n_channels=9,
        d_model=48,
        d_inner=96,
        d_state=16,
        n_layers=4,
        n_classes=6,
        kernel_size=4,
        dt_rank=3,
        dropout=0.1,
    ),
    "gru": dict(n_channels=9, hidden_size=96, n_layers=2, n_classes=6, dropout=0.1),
    "tcn": dict(
        n_channels=9,
        channels=48,
        dilation_base=2,
        n_blocks=5,
        kernel_size=3,
        n_classes=6,
        dropout=0.1,
    ),
    "transformer": dict(
        n_channels=9,
        d_model=48,
        nhead=4,
        n_layers=3,
        dim_feedforward=96,
        max_len=128,
        n_classes=6,
        dropout=0.1,
    ),
}


def build_model(name: str, config: dict | None = None) -> nn.Module:
    """Build a model by name, optionally overriding default hyperparameters."""
    name = name.lower()
    if name not in DEFAULT_MODEL_CONFIGS:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    cfg = dict(DEFAULT_MODEL_CONFIGS[name])
    if config:
        cfg.update(config)
    if name == "mamba1":
        return MambaModel(**cfg)
    if name == "gru":
        return GRUClassifier(**cfg)
    if name == "tcn":
        return TCNClassifier(**cfg)
    if name == "transformer":
        return TransformerClassifier(**cfg)
    raise AssertionError(name)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))
