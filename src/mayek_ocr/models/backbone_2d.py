"""MayekFormer-2D v2 Backbone: IBN Multi-Scale Stem + Anisotropic 2D-RoPE MayekAxialMixer.

Key script-native innovations:
1. IBN (50% InstanceNorm / 50% BatchNorm) in early stem stages strips ink/lighting/paper style bias.
2. Preserves a 4-row vertical feature grid (H=64 -> H'=4, W'=W/4) instead of collapsing H -> 1.
3. Every MayekAxialMixer block runs parallel 3x3 (hooks/loops) + 3x1 (vertical Cheitap) +
   1x5 (horizontal Apun Iyek C1+꯭+C2 conjunct span) depthwise convolutions before 2D-RoPE SDPA + SwiGLU.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class IBN2d(nn.Module):
    """Instance-Batch Dual Normalization (50% IN for style invariance, 50% BN for contrast)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.half = channels // 2
        self.inorm = nn.InstanceNorm2d(self.half, affine=True)
        self.bnorm = nn.BatchNorm2d(channels - self.half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.half, x.shape[1] - self.half], dim=1)
        return torch.cat([self.inorm(x1), self.bnorm(x2)], dim=1)


class ConvResBlock(nn.Module):
    """Residual convolutional stage block with optional IBN normalization."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Tuple[int, int],
        use_ibn: bool = False,
    ) -> None:
        super().__init__()
        norm_cls = IBN2d if use_ibn else nn.BatchNorm2d
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = norm_cls(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_ch)

        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + identity)


class IBNMultiScaleStem(nn.Module):
    """Downsamples [B, 3, 64, W] -> [B, d_model, 4, W//4] preserving vertical orthographic geometry."""

    def __init__(
        self,
        in_channels: int = 3,
        dims: Tuple[int, int, int, int] = (64, 128, 256, 384),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = dims
        self.stage1 = nn.Sequential(
            ConvResBlock(in_channels, c1, stride=(2, 2), use_ibn=True),  # 64->32, W->W/2
            ConvResBlock(c1, c1, stride=(1, 1), use_ibn=True),
        )
        self.stage2 = nn.Sequential(
            ConvResBlock(c1, c2, stride=(2, 2), use_ibn=True),           # 32->16, W/2->W/4
            ConvResBlock(c2, c2, stride=(1, 1), use_ibn=True),
        )
        self.stage3 = ConvResBlock(c2, c3, stride=(2, 1), use_ibn=False) # 16->8, W/4
        self.stage4 = ConvResBlock(c3, c4, stride=(2, 1), use_ibn=False) # 8->4,  W/4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x  # [B, d_model, 4, W//4]


# ---------------------------------------------------------------------------
# Anisotropic 2D Rotary Position Embeddings (2D-RoPE)
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def build_1d_rope(seq_len: int, dim: int, device: torch.device, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (cos, sin) tables of shape [seq_len, dim] in FP32."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, dim/2]
    emb = torch.repeat_interleave(freqs, 2, dim=-1)  # [L, dim]
    return emb.cos(), emb.sin()


def apply_rope(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to tensor q [B, Heads, L, HeadDim]."""
    c = cos.to(dtype=q.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(dtype=q.dtype).unsqueeze(0).unsqueeze(0)
    return (q * c) + (_rotate_half(q) * s)


def build_anisotropic_2d_rope(
    h: int,
    w: int,
    head_dim: int,
    device: torch.device,
    base_y: float = 100.0,
    base_x: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build anisotropic 2D-RoPE tables [H*W, head_dim] allocating 25% dim to y and 75% to x."""
    y_dim = max(2, (head_dim // 4 // 2) * 2)
    x_dim = head_dim - y_dim

    cos_y, sin_y = build_1d_rope(h, y_dim, device=device, base=base_y)  # [H, y_dim]
    cos_x, sin_x = build_1d_rope(w, x_dim, device=device, base=base_x)  # [W, x_dim]

    cos_y = cos_y.unsqueeze(1).expand(h, w, y_dim).reshape(h * w, y_dim)
    sin_y = sin_y.unsqueeze(1).expand(h, w, y_dim).reshape(h * w, y_dim)
    cos_x = cos_x.unsqueeze(0).expand(h, w, x_dim).reshape(h * w, x_dim)
    sin_x = sin_x.unsqueeze(0).expand(h, w, x_dim).reshape(h * w, x_dim)

    return torch.cat([cos_y, cos_x], dim=-1), torch.cat([sin_y, sin_x], dim=-1)


# ---------------------------------------------------------------------------
# Orthographic Axial Conv + 2D-RoPE Hybrid Encoder Block
# ---------------------------------------------------------------------------

class OrthographicAxialConv(nn.Module):
    """Multi-scale anisotropic depthwise conv tailored to Meetei Mayek glyph geometry:
    - 3x3: local strokes, hooks, and loops
    - 3x1: vertical Cheitap/Unap attachment to base consonant
    - 1x5: horizontal Apun Iyek (U+ABED) two-consonant underline span
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, d_model)
        self.dw_3x3 = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.dw_3x1 = nn.Conv2d(d_model, d_model, kernel_size=(3, 1), padding=(1, 0), groups=d_model, bias=False)
        self.dw_1x5 = nn.Conv2d(d_model, d_model, kernel_size=(1, 5), padding=(0, 2), groups=d_model, bias=False)
        self.pw = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.gamma = nn.Parameter(torch.full((1, d_model, 1, 1), 0.25))

    def forward(self, x_2d: torch.Tensor) -> torch.Tensor:
        h = self.norm(x_2d)
        mixed = self.dw_3x3(h) + self.dw_3x1(h) + self.dw_1x5(h)
        return x_2d + self.gamma * self.pw(self.act(mixed))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_mult: float = 2.6667, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = int(round(d_model * ffn_mult / 64)) * 64
        self.w12 = nn.Linear(d_model, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class MayekAxialMixerBlock(nn.Module):
    """Hybrid 2D Encoder block: OrthographicAxialConv -> Anisotropic 2D-RoPE SDPA -> SwiGLU."""

    def __init__(
        self,
        d_model: int = 384,
        num_heads: int = 6,
        ffn_mult: float = 2.6667,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.axial_conv = OrthographicAxialConv(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_mult=ffn_mult, dropout=dropout)

    def forward(
        self,
        x_2d: torch.Tensor,
        cos_2d: torch.Tensor,
        sin_2d: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Orthographic Axial Local Stroke Mixing on [B, C, H', W']
        x_2d = self.axial_conv(x_2d)
        b, c, h, w = x_2d.shape
        x = x_2d.flatten(2).transpose(1, 2)  # [B, H'*W', C]

        # 2. Anisotropic 2D-RoPE Multi-Head Self-Attention
        h_norm = self.norm1(x)
        qkv = self.qkv(h_norm).view(b, h * w, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, Heads, HeadDim]
        q = apply_rope(q.transpose(1, 2), cos_2d, sin_2d)
        k = apply_rope(k.transpose(1, 2), cos_2d, sin_2d)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop.p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, h * w, c)
        x = x + self.drop(self.proj(attn_out))

        # 3. SwiGLU FFN
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x.transpose(1, 2).contiguous().view(b, c, h, w)


class MayekFormer2DEncoder(nn.Module):
    """Full 2D visual encoder returning uncollapsed [B, C, 4, W//4] 2D orthographic grid."""

    def __init__(
        self,
        in_channels: int = 3,
        stem_channels: Tuple[int, int, int, int] = (64, 128, 256, 384),
        num_layers: int = 6,
        num_heads: int = 6,
        ffn_mult: float = 2.6667,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        d_model = stem_channels[-1]
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.stem = IBNMultiScaleStem(in_channels=in_channels, dims=stem_channels)
        self.blocks = nn.ModuleList(
            [
                MayekAxialMixerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns:
        - stem_feat: [B, C, 4, W'] (for training-only GRL adversarial head)
        - grid_2d:   [B, 4, W', C] (2D-RoPE encoded grid for TriBand & OrthoRefine-2D)
        """
        stem_feat = self.stem(x)  # [B, C, 4, W']
        _, _, h, w = stem_feat.shape
        cos_2d, sin_2d = build_anisotropic_2d_rope(h, w, self.head_dim, device=x.device)

        feat = stem_feat
        for blk in self.blocks:
            feat = blk(feat, cos_2d, sin_2d)

        # Permute to [B, H', W', C] and apply final LayerNorm
        grid_2d = self.final_norm(feat.permute(0, 2, 3, 1).contiguous())
        return stem_feat, grid_2d
