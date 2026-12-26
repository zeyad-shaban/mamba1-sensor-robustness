"""A readable, faithful Mamba-1 (selective SSM) classifier for sensor windows.

Design notes / differences from the original learning notebook
---------------------------------------------------------------
The original notebook had the right high-level structure but several issues
that make it unsuitable as a baseline:

1. ``Softplus`` was applied *before* ``dt`` was formed, and ``dt`` was not
   projected through the low-rank Mamba-1 parameterisation.
2. ``B`` and ``C`` were not produced by the shared projection used by Mamba-1,
   and ``dt`` had no learnable bias.
3. Blocks had no pre-norm, the residual path was not compatible with a stable
   stack of blocks, and the model used a token ``nn.Embedding`` although HAR
   inputs are continuous 9-channel windows.
4. The forward pass pooled nothing; a classifier needs a fixed-size summary.

This file preserves the user's class/variable vocabulary (``SelectiveSSM``,
``MambaBlock``, ``MambaModel``, ``delta_linear``, ``A_log``, ``D_skip``,
``input_proj``, ``out_proj``, ``depthwise_conv``, ``rms_layer``, ``out_layer``)
while implementing the official Mamba-1 equations:

    dt_t   = softplus(Linear(dt_rank -> D)(Linear(D -> dt_rank)(u_t)) + b_dt)
    A      = -exp(A_log)                                  (D, N)
    h_t    = exp(dt_t A) * h_{t-1} + dt_t * B_t * u_t     (B, L, D, N)
    y_t    = sum_N C_t * h_t + D_skip * u_t

The selective scan is computed with the same doubling (Hillis-Steele) scan as
the original notebook: O(log L) parallel steps, O(B L D N) memory.  See
``selective_scan_reference`` for the sequential definition used by tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    """Inverse of softplus for positive inputs (official Mamba init helper)."""
    if not torch.all(x > 0):
        raise ValueError("inverse_softplus expects strictly positive inputs")
    return x + torch.log(-torch.expm1(-x))


class SelectiveSSM(nn.Module):
    """Selective state-space model (Mamba-1 core) with a parallel scan.

    Args:
        D: Inner feature width (number of independent scalar SSMs per token).
        N: SSM state size.
        dt_rank: Rank of the low-rank ``dt`` projection.  ``None`` uses
            ``ceil(D / 16)`` as in Mamba-1's official defaults.
    """

    def __init__(self, D: int, N: int, dt_rank: int | None = None):
        super().__init__()
        self.D = int(D)
        self.N = int(N)
        self.dt_rank = int(max(1, math.ceil(D / 16))) if dt_rank is None else int(dt_rank)

        # Low-rank delta projection: dt_rank -> D (Mamba-1's dt_proj).
        self.delta_linear = nn.Linear(self.dt_rank, D, bias=False)
        # Learnable bias => initial step sizes on the order of 0.001..0.1 s.
        self.dt_bias = nn.Parameter(torch.empty(D))
        # Shared projection for dt, B and C (faster than three separate GEMMs).
        self.x_proj = nn.Linear(D, self.dt_rank + 2 * N, bias=False)

        # Official Mamba-1 initialisation: A = -[1, 2, ..., N] per channel.
        A_init = torch.arange(1, N + 1, dtype=torch.float32).repeat(D, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D_skip = nn.Parameter(torch.ones(D))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Official Mamba-1 default: dt_bias ~ log-uniform in [dt_min, dt_max].
        dt = torch.empty(self.D).uniform_(math.log(0.001), math.log(0.1)).exp()
        with torch.no_grad():
            self.dt_bias.copy_(_inverse_softplus(dt))

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the selective scan.

        Args:
            x: (B, L, D) post-convolution, post-SiLU token features.
            h0: Optional (B, D, N) initial state.  ``None`` starts at zero.
        Returns:
            y: (B, L, D) SSM outputs (skip connection included).
        """
        Bsz, L, D = x.shape
        if D != self.D:
            raise ValueError(f"expected last dimension {self.D}, got {D}")

        projected = self.x_proj(x)  # (B, L, dt_rank + 2N)
        delta_raw, B_t, C_t = torch.split(
            projected, [self.dt_rank, self.N, self.N], dim=-1
        )
        # Low-rank delta projection, plus bias, then softplus (official Mamba-1).
        delta = F.softplus(self.delta_linear(delta_raw) + self.dt_bias)  # (B, L, D)

        A = -torch.exp(self.A_log)  # (D, N), negative
        # Discretisation (zero-order hold with B_t already projected from x).
        dA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, D, N)
        dB = delta.unsqueeze(-1) * B_t.unsqueeze(2) * x.unsqueeze(-1)  # (B, L, D, N)

        # Inclusive associative scan: (a, b) compose as
        # (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2).
        step = 1
        while step < L:
            dA_next = torch.cat([dA[:, :step], dA[:, step:] * dA[:, :-step]], dim=1)
            dB_next = torch.cat(
                [dB[:, :step], dA[:, step:] * dB[:, :-step] + dB[:, step:]], dim=1
            )
            dA, dB = dA_next, dB_next
            step *= 2

        if h0 is None:
            h = dB
        else:
            if h0.shape != (Bsz, D, self.N):
                raise ValueError(f"h0 must be {(Bsz, D, self.N)}, got {tuple(h0.shape)}")
            h = h0.unsqueeze(1) * dA + dB

        y = (C_t.unsqueeze(2) * h).sum(dim=-1) + self.D_skip * x  # (B, L, D)
        return y


def selective_scan_reference(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D_skip: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sequential O(L) reference used to validate the parallel scan.

    All tensors are in the same layout as ``SelectiveSSM``:
    u, delta: (B, L, D); A: (D, N); B, C: (B, L, N); h0: (B, D, N).
    """
    Bsz, L, D = u.shape
    h = u.new_zeros(Bsz, D, A.shape[1]) if h0 is None else h0
    ys = []
    for t in range(L):
        dA_t = torch.exp(delta[:, t].unsqueeze(-1) * A.unsqueeze(0))
        dB_t = delta[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)
        h = dA_t * h + dB_t
        ys.append((C[:, t].unsqueeze(1) * h).sum(dim=-1))
    y = torch.stack(ys, dim=1)
    if D_skip is not None:
        y = y + u * D_skip
    return y


class MambaBlock(nn.Module):
    """Pre-norm Mamba-1 residual block (gated branch + depthwise conv + SSM).

    Args mirror the original notebook: ``D_embed`` is the model width and
    ``D`` is the expanded inner width (``expand * D_embed``).
    """

    def __init__(
        self,
        D_embed: int,
        D: int,
        N: int,
        kernel_size: int = 4,
        dt_rank: int | None = None,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.D_embed = int(D_embed)
        self.D = int(D)  # inner / expanded width
        self.N = int(N)
        self.kernel_size = int(kernel_size)

        # Pre-norm is part of the official Mamba block wrapper.
        self.norm = nn.RMSNorm(D_embed, eps=norm_eps)
        self.input_proj = nn.Linear(D_embed, 2 * D, bias=False)
        self.depthwise_conv = nn.Conv1d(
            D, D, kernel_size=kernel_size, groups=D, padding=kernel_size - 1, bias=True
        )
        self.ssm_block = SelectiveSSM(D, N, dt_rank=dt_rank)
        self.out_proj = nn.Linear(D, D_embed, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D_embed) -> (B, L, D_embed)."""
        residual = x
        x_norm = self.norm(x)

        x_content, z_gate = self.input_proj(x_norm).chunk(2, dim=-1)  # (B, L, D) each

        # Content branch: causal depthwise conv -> SiLU -> selective SSM.
        x_content = x_content.transpose(1, 2)  # (B, D, L)
        x_content = self.depthwise_conv(x_content)[..., : x.shape[1]]  # causal trim
        x_content = F.silu(x_content).transpose(1, 2)

        h0 = x.new_zeros(x.shape[0], self.D, self.N)
        x_content = self.ssm_block(x_content, h0)

        # Gate branch.
        z_gate = F.silu(z_gate)

        out = self.out_proj(z_gate * x_content)
        return out + residual


@dataclass
class MambaConfig:
    """Configuration for :class:`MambaModel` (also stored in result metadata)."""

    n_channels: int = 9
    d_model: int = 48
    d_inner: int = 96
    d_state: int = 16
    n_layers: int = 4
    n_classes: int = 6
    kernel_size: int = 4
    dt_rank: int | None = 3
    dropout: float = 0.1
    norm_eps: float = 1e-5


class MambaModel(nn.Module):
    """Vanilla Mamba-1 encoder adapted for continuous sensor-window classification.

    Architecture is unchanged from vanilla Mamba-1: linear input projection,
    ``n_layers`` Mamba blocks, final RMSNorm, and a linear classifier on the
    time-averaged token features.  No architecture modifications (no masks,
    no imputation module, no bidirectional scan, no Mamba-2) are used.
    """

    def __init__(
        self,
        n_channels: int = 9,
        d_model: int = 48,
        d_inner: int = 96,
        d_state: int = 16,
        n_layers: int = 4,
        n_classes: int = 6,
        kernel_size: int = 4,
        dt_rank: int | None = 3,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.config = MambaConfig(
            n_channels=n_channels,
            d_model=d_model,
            d_inner=d_inner,
            d_state=d_state,
            n_layers=n_layers,
            n_classes=n_classes,
            kernel_size=kernel_size,
            dt_rank=dt_rank,
            dropout=dropout,
            norm_eps=norm_eps,
        )
        # Continuous-input analogue of the original notebook's ``embed_layer``.
        self.input_proj = nn.Linear(n_channels, d_model)
        self.mamba_blocks = nn.ModuleList(
            [
                MambaBlock(
                    D_embed=d_model,
                    D=d_inner,
                    N=d_state,
                    kernel_size=kernel_size,
                    dt_rank=dt_rank,
                    norm_eps=norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.rms_layer = nn.RMSNorm(d_model, eps=norm_eps)
        self.dropout = nn.Dropout(dropout)
        self.out_layer = nn.Linear(d_model, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return time-averaged penultimate features, (B, d_model)."""
        if x.ndim != 3 or x.shape[-1] != self.config.n_channels:
            raise ValueError(
                f"expected input (B, L, {self.config.n_channels}), got {tuple(x.shape)}"
            )
        x = self.input_proj(x)  # (B, L, d_model)
        for block in self.mamba_blocks:
            x = block(x)
        x = self.rms_layer(x).mean(dim=1)  # time pooling for window classification
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.dropout(self.forward_features(x)))
