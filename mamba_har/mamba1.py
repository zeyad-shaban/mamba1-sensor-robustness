from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    if not torch.all(x > 0):
        raise ValueError("inverse_softplus expects strictly positive inputs")
    return x + torch.log(-torch.expm1(-x))


class SelectiveSSM(nn.Module):
    def __init__(self, D: int, N: int, dt_rank: int | None = None):
        super().__init__()
        self.D = int(D)
        self.N = int(N)
        self.dt_rank = int(max(1, math.ceil(D / 16))) if dt_rank is None else int(dt_rank)

        self.delta_linear = nn.Linear(self.dt_rank, D, bias=False)
        self.dt_bias = nn.Parameter(torch.empty(D))
        self.x_proj = nn.Linear(D, self.dt_rank + 2 * N, bias=False)

        A_init = torch.arange(1, N + 1, dtype=torch.float32).repeat(D, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D_skip = nn.Parameter(torch.ones(D))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        dt = torch.empty(self.D).uniform_(math.log(0.001), math.log(0.1)).exp()
        with torch.no_grad():
            self.dt_bias.copy_(_inverse_softplus(dt))

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        Bsz, L, D = x.shape
        if D != self.D:
            raise ValueError(f"expected last dimension {self.D}, got {D}")

        projected = self.x_proj(x)
        delta_raw, B_t, C_t = torch.split(
            projected, [self.dt_rank, self.N, self.N], dim=-1
        )
        delta = F.softplus(self.delta_linear(delta_raw) + self.dt_bias)

        A = -torch.exp(self.A_log)
        dA = torch.exp(delta.unsqueeze(-1) * A)
        dB = delta.unsqueeze(-1) * B_t.unsqueeze(2) * x.unsqueeze(-1)

        # inclusive scan: (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)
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

        return (C_t.unsqueeze(2) * h).sum(dim=-1) + self.D_skip * x


def selective_scan_reference(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D_skip: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
) -> torch.Tensor:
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
        self.D = int(D)
        self.N = int(N)
        self.kernel_size = int(kernel_size)

        self.norm = nn.RMSNorm(D_embed, eps=norm_eps)
        self.input_proj = nn.Linear(D_embed, 2 * D, bias=False)
        self.depthwise_conv = nn.Conv1d(
            D, D, kernel_size=kernel_size, groups=D, padding=kernel_size - 1, bias=True
        )
        self.ssm_block = SelectiveSSM(D, N, dt_rank=dt_rank)
        self.out_proj = nn.Linear(D, D_embed, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x)
        x_content, z_gate = self.input_proj(x_norm).chunk(2, dim=-1)

        x_content = x_content.transpose(1, 2)
        x_content = self.depthwise_conv(x_content)[..., : x.shape[1]]
        x_content = F.silu(x_content).transpose(1, 2)

        h0 = x.new_zeros(x.shape[0], self.D, self.N)
        x_content = self.ssm_block(x_content, h0)
        z_gate = F.silu(z_gate)

        return self.out_proj(z_gate * x_content) + residual


@dataclass
class MambaConfig:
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
        if x.ndim != 3 or x.shape[-1] != self.config.n_channels:
            raise ValueError(
                f"expected input (B, L, {self.config.n_channels}), got {tuple(x.shape)}"
            )
        x = self.input_proj(x)
        for block in self.mamba_blocks:
            x = block(x)
        return self.rms_layer(x).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.dropout(self.forward_features(x)))
