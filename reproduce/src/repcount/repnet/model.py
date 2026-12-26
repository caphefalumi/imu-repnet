"""IMU-RepNet: 1-D CNN embeddings, a temporal self-similarity bottleneck, per-token period prediction.

The design follows RepNet (Dwibedi et al., CVPR 2020) for wrist IMU windows. The predictor sees only
the self-similarity matrix, so it learns what repetition looks like rather than what one exercise
looks like. Each token gets a periodicity score and a distribution over period lengths; the rep
density of a token is ``periodicity * E[1 / T]``, and summing density over time gives the count.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def period_bins(cfg: dict[str, Any]) -> np.ndarray:
    """Centers of the log-spaced period classes, in seconds."""
    lo, hi = cfg["period_range_s"]
    return np.geomspace(lo, hi, cfg["n_period_bins"])


class ResBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad, dilation=dilation)
        self.norm1, self.norm2 = nn.GroupNorm(8, c_out), nn.GroupNorm(8, c_out)
        self.skip = nn.Identity() if c_in == c_out and stride == 1 else nn.Conv1d(c_in, c_out, 1, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(y)) + self.skip(x))


class Encoder1d(nn.Module):
    """``(B, 6, W)`` to per-token embeddings ``(B, n_tokens, embed_dim)``; one stride-2 stage."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        c, k = cfg["channels"], cfg["kernel"]
        self.stem = nn.Sequential(nn.Conv1d(6, c[0], k, padding=k // 2), nn.GroupNorm(8, c[0]), nn.ReLU())
        self.blocks = nn.Sequential(ResBlock1d(c[0], c[1], k, stride=2), ResBlock1d(c[1], c[2], k, dilation=2),
                                    ResBlock1d(c[2], c[2], k, dilation=4))
        self.out = nn.Conv1d(c[2], cfg["embed_dim"], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(self.stem(x))).transpose(1, 2)


def self_similarity(e: torch.Tensor, log_temperature: torch.Tensor) -> torch.Tensor:
    """Row-softmaxed negative squared distances of ``(B, T, D)``, scaled so a uniform row is 1."""
    g = e @ e.transpose(1, 2)
    diag = g.diagonal(dim1=1, dim2=2)
    d2 = (diag.unsqueeze(1) + diag.unsqueeze(2) - 2 * g).clamp_min(0.0) / e.shape[-1]
    return F.softmax(-d2 / log_temperature.exp(), dim=-1) * e.shape[1]


class IMURepNet(nn.Module):
    """Returns per-token periodicity logits ``(B, T)`` and period logits ``(B, T, K)``."""

    def __init__(self, cfg: dict[str, Any], n_tokens: int, use_tsm: bool = True) -> None:
        super().__init__()
        self.use_tsm = use_tsm
        self.n_tokens = n_tokens
        self.encoder = Encoder1d(cfg)
        d = cfg["d_model"]
        if use_tsm:
            self.log_temperature = nn.Parameter(torch.tensor(float(np.log(cfg["temperature"]))))
            c1, c2 = cfg["tsm_conv_channels"], cfg["tsm_row_channels"]
            self.tsm_conv = nn.Sequential(nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.Conv2d(c1, c2, 3, padding=1),
                                          nn.ReLU())
            self.to_token = nn.Linear(c2 * n_tokens, d)
        else:
            self.to_token = nn.Linear(cfg["embed_dim"], d)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, cfg["n_head"], cfg["ff_dim"], cfg["dropout"], batch_first=True,
                                           norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg["n_layers"], enable_nested_tensor=False)
        self.periodicity_head = nn.Linear(d, 1)
        self.period_head = nn.Linear(d, cfg["n_period_bins"])
        self.register_buffer("rate_per_bin", torch.tensor(1.0 / period_bins(cfg), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.encoder(x)
        if self.use_tsm:
            s = self_similarity(e, self.log_temperature).unsqueeze(1)
            b, t = s.shape[0], s.shape[-1]
            h = self.to_token(self.tsm_conv(s).transpose(1, 2).reshape(b, t, -1))
        else:
            h = self.to_token(e)
        h = self.transformer(h + self.pos)
        return self.periodicity_head(h).squeeze(-1), self.period_head(h)

    def density_parts(self, periodicity_logits: torch.Tensor, period_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token periodicity probability and expected rep rate ``E[1/T]`` (reps per second)."""
        rate = (F.softmax(period_logits, dim=-1) * self.rate_per_bin).sum(dim=-1)
        return torch.sigmoid(periodicity_logits), rate


def soft_period_targets(period_s: torch.Tensor, bins_s: torch.Tensor, sigma_bins: float) -> torch.Tensor:
    """Gaussian targets on the log-spaced bins for ``(...)`` periods in seconds; adds a last dim of size K."""
    step = torch.log(bins_s[1] / bins_s[0])
    dist = (torch.log(period_s).unsqueeze(-1) - torch.log(bins_s)) / step
    t = torch.exp(-0.5 * (dist / sigma_bins) ** 2)
    return t / t.sum(dim=-1, keepdim=True)
