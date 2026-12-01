"""Zero-Initialized Residual Thin-Plate Spline (TPS) Rectifier with Identity Warmup.

Prevents early-epoch STN divergence by initializing predicted fiducial offsets to exact
zero around the canonical top/bottom line grid and gating residual warp by `alpha: 0 -> 1`.
All TPS matrix math runs in FP32 for numerical stability under BF16/FP16 autocast.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroInitTPSRectifier(nn.Module):
    """Lightweight K-fiducial residual TPS rectifier for curved/skewed text lines."""

    def __init__(
        self,
        in_channels: int = 3,
        num_fiducials: int = 16,
        max_offset: float = 0.25,
    ) -> None:
        super().__init__()
        if num_fiducials % 2 != 0 or num_fiducials < 4:
            raise ValueError("num_fiducials must be an even integer >= 4 (top + bottom).")
        self.num_fiducials = num_fiducials
        self.max_offset = max_offset
        self.register_buffer("warmup_alpha", torch.tensor(1.0, dtype=torch.float32))

        # Lightweight localization backbone (~0.45M params)
        self.loc_net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4, 256),
            nn.SiLU(inplace=True),
        )
        self.offset_head = nn.Linear(256, num_fiducials * 2)
        # Exact zero initialization -> exact identity transform at step 0
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

        # Canonical target fiducial points C in [-1, 1] x [-1, 1]
        k_half = num_fiducials // 2
        xs = torch.linspace(-1.0, 1.0, k_half)
        top = torch.stack([xs, torch.full_like(xs, -1.0)], dim=-1)
        bot = torch.stack([xs, torch.full_like(xs, 1.0)], dim=-1)
        c_canonical = torch.cat([top, bot], dim=0)  # [K, 2]
        self.register_buffer("c_canonical", c_canonical)

        # Precompute inverse TPS basis matrix for canonical points C
        inv_delta_c = self._build_inv_delta_c(c_canonical)
        self.register_buffer("inv_delta_c", inv_delta_c)

    @staticmethod
    def _tps_rbf(dist_sq: torch.Tensor) -> torch.Tensor:
        return dist_sq * torch.log(dist_sq.clamp(min=1e-6))

    @classmethod
    def _build_inv_delta_c(cls, c: torch.Tensor) -> torch.Tensor:
        k = c.shape[0]
        diff = c.unsqueeze(1) - c.unsqueeze(0)  # [K, K, 2]
        dist_sq = (diff ** 2).sum(dim=-1)
        k_mat = cls._tps_rbf(dist_sq)

        ones = torch.ones((k, 1), dtype=torch.float32)
        p_mat = torch.cat([ones, c], dim=1)  # [K, 3]
        top_row = torch.cat([k_mat, p_mat], dim=1)  # [K, K+3]
        bot_row = torch.cat([p_mat.T, torch.zeros((3, 3), dtype=torch.float32)], dim=1)  # [3, K+3]
        delta_c = torch.cat([top_row, bot_row], dim=0)  # [K+3, K+3]
        # Small Tikhonov ridge for guaranteed invertibility
        delta_c = delta_c + 1e-5 * torch.eye(k + 3, dtype=torch.float32)
        return torch.linalg.inv(delta_c)

    def _build_grid_basis(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        p_grid = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # [H*W, 2]

        c = self.c_canonical.to(device=device, dtype=torch.float32)  # [K, 2]
        diff = p_grid.unsqueeze(1) - c.unsqueeze(0)  # [H*W, K, 2]
        dist_sq = (diff ** 2).sum(dim=-1)
        rbf = self._tps_rbf(dist_sq)  # [H*W, K]
        ones = torch.ones((p_grid.shape[0], 1), device=device, dtype=torch.float32)
        return torch.cat([rbf, ones, p_grid], dim=1)  # [H*W, K+3]

    def set_warmup_alpha(self, alpha: float) -> None:
        self.warmup_alpha.fill_(float(max(0.0, min(1.0, alpha))))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rectify batch `x` [B, C, H, W]. Returns (rectified_x, reg_loss)."""
        b, _, h, w = x.shape
        alpha = float(self.warmup_alpha.item())
        if alpha <= 0.0:
            return x, x.new_zeros(())

        # Keep localization & TPS grid math in FP32 to prevent half-precision instability
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float()
            feat = self.loc_net(x_f32)
            raw_delta = torch.tanh(self.offset_head(feat)).view(b, self.num_fiducials, 2)
            delta = raw_delta * (self.max_offset * alpha)
            c_pred = self.c_canonical.unsqueeze(0) + delta  # [B, K, 2]

            # Regularize against large warps & horizontal self-intersections
            k_half = self.num_fiducials // 2
            top_x = c_pred[:, :k_half, 0]
            bot_x = c_pred[:, k_half:, 0]
            mono_penalty = (
                F.relu(0.05 - (top_x[:, 1:] - top_x[:, :-1])).mean()
                + F.relu(0.05 - (bot_x[:, 1:] - bot_x[:, :-1])).mean()
            )
            reg_loss = (delta ** 2).mean() + 2.0 * mono_penalty

            zeros = torch.zeros((b, 3, 2), device=x.device, dtype=torch.float32)
            # Residual TPS formulation: warp displacement from `delta` added onto exact identity grid.
            # Guarantees exact identity (atol < 1e-6) whenever delta == 0, even with ridge regularization.
            y_delta = torch.cat([delta, zeros], dim=1)  # [B, K+3, 2]
            tps_params = torch.matmul(self.inv_delta_c.unsqueeze(0), y_delta)  # [B, K+3, 2]

            p_basis = self._build_grid_basis(h, w, x.device)  # [H*W, K+3]
            grid_offset = torch.matmul(p_basis.unsqueeze(0), tps_params).view(b, h, w, 2)

            ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=torch.float32)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            id_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, H, W, 2]
            sampling_grid = id_grid + grid_offset

            rectified = F.grid_sample(
                x_f32,
                sampling_grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )

        return rectified.to(dtype=x.dtype), reg_loss.to(dtype=x.dtype)
