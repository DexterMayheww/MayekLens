"""Soft-Band Vertical Attention Router + Tri-Band Spatial Cross-Gating.

Upgrades the original rigid 3-band stride slicing:
1. SoftBandVerticalRouter dynamically routes H'=4 vertical feature rows into 3 learned
   semantic orthographic bands (Top marks, Core Mapi/Lonsum/side-vowels, Bottom Unap/Apun)
   independently at every x-column — absorbing handwriting baseline drift and page curvature.
2. TriBandCrossGating performs local +/-2 column cross-band gating (Top <-> Core <-> Bottom)
   so slanted diacritics and spanning Apun bars bind tightly to their parent consonants.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftBandVerticalRouter(nn.Module):
    """Per-column vertical attention pooling [B, H'=4, W', C] -> [B, 3, W', C]."""

    def __init__(self, d_model: int = 384, num_bands: int = 3, max_rows: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_bands = num_bands
        self.row_pos = nn.Parameter(torch.randn(1, max_rows, 1, d_model) * 0.02)
        self.band_queries = nn.Parameter(torch.randn(num_bands, d_model) * 0.02)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.val_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_model ** -0.5

    def forward(self, grid_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args:
            grid_2d: [B, H', W', C]
        Returns:
            bands: [B, 3, W', C] (Band 0=Top, Band 1=Core, Band 2=Bottom)
            attn_weights: [B, W', 3, H'] (interpretable vertical attention maps)
        """
        _, h, _, _ = grid_2d.shape
        x = grid_2d + self.row_pos[:, :h, :, :]
        k = self.key_proj(x)  # [B, H', W', C]
        v = self.val_proj(x)  # [B, H', W', C]

        # Dot-product attention along vertical axis H' for each x-column
        # scores: [B, W', 3, H']
        scores = torch.einsum("mc,bhwc->bwmh", self.band_queries, k) * self.scale
        attn = F.softmax(scores, dim=-1)
        bands = torch.einsum("bwmh,bhwc->bmwc", attn, v)  # [B, 3, W', C]
        return bands, attn


class TriBandCrossGating(nn.Module):
    """Local +/-2 column cross-band gating between Top, Core, and Bottom orthographic bands."""

    def __init__(self, d_model: int = 384, dropout: float = 0.1) -> None:
        super().__init__()
        self.router = SoftBandVerticalRouter(d_model=d_model, num_bands=3)
        self.band_embed = nn.Parameter(torch.randn(1, 3, 1, d_model) * 0.02)

        # Local +/-2 horizontal window (kernel_size=5) to capture slanted diacritics & Apun spans
        self.top_ctx = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.bot_ctx = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.core_ctx = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)

        self.gate_top_to_core = nn.Linear(d_model * 2, d_model)
        self.gate_bot_to_core = nn.Linear(d_model * 2, d_model)
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, grid_2d: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Args:
            grid_2d: [B, H'=4, W', C]
        Returns:
            h_seq: [B, W', C] fused sequence for Orthographic CTC
            (top_b, core_b, bot_b): refined band tensors each [B, W', C]
        """
        bands, _ = self.router(grid_2d)  # [B, 3, W', C]
        bands = bands + self.band_embed

        top_b = bands[:, 0]   # [B, W', C]
        core_b = bands[:, 1]  # [B, W', C]
        bot_b = bands[:, 2]   # [B, W', C]

        # Local +/-2 column context aggregation
        top_local = self.top_ctx(top_b.transpose(1, 2)).transpose(1, 2)
        bot_local = self.bot_ctx(bot_b.transpose(1, 2)).transpose(1, 2)
        core_local = self.core_ctx(core_b.transpose(1, 2)).transpose(1, 2)

        # Cross-gating: Top & Bottom marks bind selectively into Core consonant columns
        g_top = torch.sigmoid(self.gate_top_to_core(torch.cat([core_local, top_local], dim=-1)))
        g_bot = torch.sigmoid(self.gate_bot_to_core(torch.cat([core_local, bot_local], dim=-1)))
        core_enriched = core_b + g_top * top_local + g_bot * bot_local

        fused = self.fuse_proj(torch.cat([top_local, core_enriched, bot_local], dim=-1))
        h_seq = self.out_norm(core_enriched + fused)
        return h_seq, (top_local, core_enriched, bot_local)
