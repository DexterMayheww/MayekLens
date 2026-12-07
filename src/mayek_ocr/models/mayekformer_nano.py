"""MayekFormer-Nano-Rep: Script-Native Ultra-Compact Meetei Mayek OCR Architecture.

Designed to achieve ~10x smaller footprint (~2-3 MiB Static INT8) and ~60-150x higher
effective throughput vs MayekFormer-2D v2.2 while maintaining >=99.7% Character Accuracy
via multi-level teacher distillation and structural re-parameterization:

1. RepMobileStem (H=64 -> H'=4, W -> W'=W/4):
   - Lightweight IBN on Stage 0 (3->32) preserves ink/lighting/dark-mode invariance.
   - Stages 1-3 use MobileOne-style multi-branch RepDW (3x3 + 3x1 vertical + 1x1 + id)
     and RepPW (dual 1x1 + id) blocks that algebraically fuse into single branchless Conv2d ops.
2. Single 2D RepOrthographicAxialBlock on [B, C, 4, W']:
   - Multi-scale anisotropic 3x3 + 3x1 + 1x5 + 1x1 + id DWConv fuses into ONE 3x5 DWConv.
3. EarlyTriBandRouter (H'=4 -> W' BEFORE deep sequence encoding):
   - Routes 4 vertical rows into Top (C/4), Core (C/2), Bottom (C/4) orthographic bands
     with +/-2 column cross-gating, cutting sequence length 4x immediately.
4. Dual-Stage Linear-Complexity Sequence Mixer (Stage A + Stage B):
   - Uses Conv2d([B, C, 1, W']) ops throughout for 100% XNNPACK/NNAPI QDQ INT8 kernel coverage.
   - Multi-scale Rep1D DWConv (k=3 + k=7 + k=15 + id -> single 1x15 DWConv, 56px span) + SE + FFN.
   - Stage A emits an Early-Exit CTC head (14 KB) gated by token confidence + Meetei orthotactic FSM.
   - Stage B adds 2 Rep1D blocks + 1 lightweight global 1D-RoPE attention layer on W' (~17 MMACs).
5. Training-Only Scaffolds (0 bytes / 0 FLOPs at export):
   - 3-Slot Factor Aux CTC heads (Base, Cheitap, Modifier), GRL domain head, and
     a linear teacher-feature projector aligning h_seq -> teacher TriBand space (384-d).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mayek_ocr.models.backbone_2d import IBN2d, apply_rope, build_1d_rope
from mayek_ocr.models.heads import GradientReversalHead, OrthographicCTCHead
from mayek_ocr.unicode_grammar import BLANK_ID, BOS_ID, EOS_ID, MASK_ID, PAD_ID, MeeteiMayekVocab


# ---------------------------------------------------------------------------
# Structural Re-parameterization Primitives (Exact Train -> Deploy Fusion)
# ---------------------------------------------------------------------------

def _fuse_conv2d_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Algebraically fold BatchNorm2d into Conv2d weights and bias."""
    w = conv.weight
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps

    std = (var + eps).sqrt()
    scale = gamma / std
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_conv = conv.bias if conv.bias is not None else torch.zeros_like(mean)
    b_fused = (b_conv - mean) * scale + beta
    return w_fused, b_fused


def _pad_kernel_2d(w: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    kh, kw = w.shape[2], w.shape[3]
    if kh == target_h and kw == target_w:
        return w
    ph = (target_h - kh) // 2
    pw = (target_w - kw) // 2
    return F.pad(w, (pw, pw, ph, ph))


def _identity_bn_to_conv2d(
    bn: nn.BatchNorm2d,
    channels: int,
    target_h: int,
    target_w: int,
    depthwise: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert a residual identity BatchNorm2d branch into an equivalent Conv2d kernel."""
    device = bn.weight.device
    dtype = bn.weight.dtype
    if depthwise:
        w = torch.zeros((channels, 1, target_h, target_w), device=device, dtype=dtype)
        w[:, 0, target_h // 2, target_w // 2] = 1.0
    else:
        w = torch.zeros((channels, channels, target_h, target_w), device=device, dtype=dtype)
        idx = torch.arange(channels, device=device)
        w[idx, idx, target_h // 2, target_w // 2] = 1.0

    std = (bn.running_var + bn.eps).sqrt()
    scale = bn.weight / std
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = (-bn.running_mean) * scale + bn.bias
    return w_fused, b_fused


class RepDWConv2d(nn.Module):
    """Multi-branch depthwise Conv2d (main + optional vertical 3x1 + 1x1 + identity) -> single Conv2d."""

    def __init__(
        self,
        channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        use_vertical_branch: bool = False,
        extra_kernels: Tuple[Tuple[int, int], ...] = (),
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.fused = False

        kh, kw = kernel_size
        self.target_h = max([kh] + [k[0] for k in extra_kernels] + ([3] if use_vertical_branch else []))
        self.target_w = max([kw] + [k[1] for k in extra_kernels])

        branches: List[nn.Sequential] = []
        all_kernels: List[Tuple[int, int]] = [kernel_size]
        if use_vertical_branch and (3, 1) not in all_kernels:
            all_kernels.append((3, 1))
        for ek in extra_kernels:
            if ek not in all_kernels:
                all_kernels.append(ek)
        if (1, 1) not in all_kernels:
            all_kernels.append((1, 1))

        for k_h, k_w in all_kernels:
            branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=(k_h, k_w),
                        stride=stride,
                        padding=(k_h // 2, k_w // 2),
                        groups=channels,
                        bias=False,
                    ),
                    nn.BatchNorm2d(channels),
                )
            )
        self.branches = nn.ModuleList(branches)
        self.id_bn: Optional[nn.BatchNorm2d] = (
            nn.BatchNorm2d(channels) if (use_identity and stride == (1, 1)) else None
        )
        self.reparam_conv: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.reparam_conv is not None:
            return self.reparam_conv(x)
        out = self.branches[0](x)
        for br in self.branches[1:]:
            out = out + br(x)
        if self.id_bn is not None:
            out = out + self.id_bn(x)
        return out

    def fuse_for_deploy(self) -> None:
        if self.fused:
            return
        w_sum = torch.zeros(
            (self.channels, 1, self.target_h, self.target_w),
            device=self.branches[0][0].weight.device,
            dtype=self.branches[0][0].weight.dtype,
        )
        b_sum = torch.zeros(self.channels, device=w_sum.device, dtype=w_sum.dtype)

        for br in self.branches:
            conv, bn = br[0], br[1]
            wf, bf = _fuse_conv2d_bn(conv, bn)
            w_sum = w_sum + _pad_kernel_2d(wf, self.target_h, self.target_w)
            b_sum = b_sum + bf

        if self.id_bn is not None:
            wi, bi = _identity_bn_to_conv2d(
                self.id_bn, self.channels, self.target_h, self.target_w, depthwise=True
            )
            w_sum = w_sum + wi
            b_sum = b_sum + bi

        fused_conv = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=(self.target_h, self.target_w),
            stride=self.stride,
            padding=(self.target_h // 2, self.target_w // 2),
            groups=self.channels,
            bias=True,
        ).to(device=w_sum.device, dtype=w_sum.dtype)
        with torch.no_grad():
            fused_conv.weight.copy_(w_sum)
            fused_conv.bias.copy_(b_sum)

        self.reparam_conv = fused_conv
        self.branches = nn.ModuleList()
        self.id_bn = None
        self.fused = True


class RepPWConv2d(nn.Module):
    """MobileOne-style over-parameterized 1x1 pointwise Conv2d (k parallel branches + id) -> single 1x1 Conv2d."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_branches: int = 2,
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.fused = False

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
                for _ in range(num_branches)
            ]
        )
        self.id_bn: Optional[nn.BatchNorm2d] = (
            nn.BatchNorm2d(out_ch) if (use_identity and in_ch == out_ch) else None
        )
        self.reparam_conv: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.reparam_conv is not None:
            return self.reparam_conv(x)
        out = self.branches[0](x)
        for br in self.branches[1:]:
            out = out + br(x)
        if self.id_bn is not None:
            out = out + self.id_bn(x)
        return out

    def fuse_for_deploy(self) -> None:
        if self.fused:
            return
        ref_w = self.branches[0][0].weight
        w_sum = torch.zeros((self.out_ch, self.in_ch, 1, 1), device=ref_w.device, dtype=ref_w.dtype)
        b_sum = torch.zeros(self.out_ch, device=ref_w.device, dtype=ref_w.dtype)

        for br in self.branches:
            wf, bf = _fuse_conv2d_bn(br[0], br[1])
            w_sum = w_sum + wf
            b_sum = b_sum + bf

        if self.id_bn is not None:
            wi, bi = _identity_bn_to_conv2d(self.id_bn, self.out_ch, 1, 1, depthwise=False)
            w_sum = w_sum + wi
            b_sum = b_sum + bi

        fused_conv = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, bias=True).to(
            device=w_sum.device, dtype=w_sum.dtype
        )
        with torch.no_grad():
            fused_conv.weight.copy_(w_sum)
            fused_conv.bias.copy_(b_sum)

        self.reparam_conv = fused_conv
        self.branches = nn.ModuleList()
        self.id_bn = None
        self.fused = True


class RepMobileBlock(nn.Module):
    """Single depthwise-separable MobileOne block with INT8-friendly Hardswish activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Tuple[int, int] = (1, 1),
        use_vertical_branch: bool = False,
    ) -> None:
        super().__init__()
        self.dw = RepDWConv2d(
            in_ch,
            kernel_size=(3, 3),
            stride=stride,
            use_vertical_branch=use_vertical_branch,
            use_identity=(stride == (1, 1)),
        )
        self.act1 = nn.Hardswish(inplace=True)
        self.pw = RepPWConv2d(in_ch, out_ch, num_branches=2, use_identity=(in_ch == out_ch))
        self.act2 = nn.Hardswish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.dw(x))
        x = self.act2(self.pw(x))
        return x

    def fuse_for_deploy(self) -> None:
        self.dw.fuse_for_deploy()
        self.pw.fuse_for_deploy()


# ---------------------------------------------------------------------------
# Stage 0-3: Ultra-Compact RepMobileStem (H=64 -> H'=4, W -> W/4)
# ---------------------------------------------------------------------------

class RepMobileStem(nn.Module):
    """Downsamples [B, 3, 64, W] -> [B, d_model, 4, W//4] with ~0.10M fused params & ~0.06 GMACs."""

    def __init__(
        self,
        in_channels: int = 3,
        dims: Tuple[int, int, int, int] = (32, 64, 128, 192),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = dims
        # Stage 0: Lightweight IBN stem preserves dark-mode/lighting invariance at tiny cost
        self.stage0 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            IBN2d(c1),
            nn.Hardswish(inplace=True),
        )
        self.stage1 = nn.Sequential(
            RepMobileBlock(c1, c2, stride=(2, 2), use_vertical_branch=True),   # 32->16, W/2->W/4
            RepMobileBlock(c2, c2, stride=(1, 1), use_vertical_branch=True),
        )
        self.stage2 = nn.Sequential(
            RepMobileBlock(c2, c3, stride=(2, 1), use_vertical_branch=True),   # 16->8,  W/4
            RepMobileBlock(c3, c3, stride=(1, 1), use_vertical_branch=True),
        )
        self.stage3 = nn.Sequential(
            RepMobileBlock(c3, c4, stride=(2, 1), use_vertical_branch=True),   # 8->4,   W/4
            RepMobileBlock(c4, c4, stride=(1, 1), use_vertical_branch=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage0(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x  # [B, d_model, 4, W//4]

    def fuse_for_deploy(self) -> None:
        for stage in (self.stage1, self.stage2, self.stage3):
            for blk in stage:
                blk.fuse_for_deploy()


# ---------------------------------------------------------------------------
# Single 2D RepOrthographicAxialBlock on [B, d_model, 4, W']
# ---------------------------------------------------------------------------

class RepOrthographicAxialBlock2D(nn.Module):
    """Single 2D orthographic context block on the 4xW' grid before Tri-Band collapse.

    Training: parallel 3x3 (hooks) + 3x1 (vertical Cheitap/Unap) + 1x5 (Apun span) + 1x1 + id.
    Deploy:   1 single 3x5 DWConv + 2-layer 1x1 inverted bottleneck FFN.
    """

    def __init__(self, d_model: int = 192, ffn_mult: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        hidden = int(round(d_model * ffn_mult / 16)) * 16
        self.dw = RepDWConv2d(
            d_model,
            kernel_size=(3, 3),
            stride=(1, 1),
            use_vertical_branch=True,
            extra_kernels=((1, 5),),
            use_identity=True,
        )
        self.act_dw = nn.Hardswish(inplace=True)
        self.pw_mix = RepPWConv2d(d_model, d_model, num_branches=2, use_identity=False)

        self.ffn_up = RepPWConv2d(d_model, hidden, num_branches=2, use_identity=False)
        self.act_ffn = nn.Hardswish(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.ffn_down = RepPWConv2d(hidden, d_model, num_branches=2, use_identity=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pw_mix(self.act_dw(self.dw(x)))
        x = x + self.ffn_down(self.drop(self.act_ffn(self.ffn_up(x))))
        return x

    def fuse_for_deploy(self) -> None:
        self.dw.fuse_for_deploy()
        self.pw_mix.fuse_for_deploy()
        self.ffn_up.fuse_for_deploy()
        self.ffn_down.fuse_for_deploy()


# ---------------------------------------------------------------------------
# Early Soft-Band Vertical Collapse + Tri-Band Cross-Gating (4xW' -> 1xW')
# ---------------------------------------------------------------------------

class EarlyTriBandRouter(nn.Module):
    """Collapses [B, C, H'=4, W'] -> [B, C, 1, W'] via soft vertical routing into 3 orthographic bands.

    Preserves Top (Nung/Cheitap), Core (Mapi/Lonsum/side vowels), and Bottom (Unap/Apun)
    semantics while cutting downstream sequence length by 4x.
    """

    def __init__(self, d_model: int = 192, max_rows: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.row_pos = nn.Parameter(torch.randn(1, d_model, max_rows, 1) * 0.02)
        # Per-column soft vertical router predicting 3 band weights over H' rows
        self.route_logits = nn.Conv2d(d_model, 3, kernel_size=1, bias=True)

        # Channel-split band projections (Top=C/4, Core=C/2, Bot=C/4 -> concat=C)
        c_top = d_model // 4
        c_bot = d_model // 4
        c_core = d_model - c_top - c_bot
        self.c_top = c_top
        self.c_core = c_core
        self.c_bot = c_bot

        self.top_proj = RepPWConv2d(d_model, c_top, num_branches=1, use_identity=False)
        self.core_proj = RepPWConv2d(d_model, c_core, num_branches=1, use_identity=False)
        self.bot_proj = RepPWConv2d(d_model, c_bot, num_branches=1, use_identity=False)

        # Local +/-2 column horizontal context on the channel-partitioned Tri-Band tensor
        self.triband_ctx = RepDWConv2d(
            d_model,
            kernel_size=(1, 5),
            stride=(1, 1),
            use_identity=True,
        )
        self.gate_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=True)
        self.fuse_pw = RepPWConv2d(d_model, d_model, num_branches=2, use_identity=True)
        self.act = nn.Hardswish(inplace=True)

        # Training-only expansion projections for 3-slot aux heads (stripped at deploy!)
        self.aux_top_up: Optional[nn.Conv2d] = nn.Conv2d(c_top, d_model, kernel_size=1, bias=False)
        self.aux_core_up: Optional[nn.Conv2d] = nn.Conv2d(c_core, d_model, kernel_size=1, bias=False)
        self.aux_bot_up: Optional[nn.Conv2d] = nn.Conv2d(c_bot, d_model, kernel_size=1, bias=False)

    def forward(
        self,
        feat_2d: torch.Tensor,
        return_bands: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Args:
            feat_2d: [B, C, H', W']
        Returns:
            seq_4d: [B, C, 1, W'] (kept 4D for 100% XNNPACK/NNAPI QDQ Conv2d speed)
            bands:  optional (top_b, core_b, bot_b) each [B, W', C] for training aux heads
        """
        h = feat_2d.shape[2]
        x = feat_2d + self.row_pos[:, :, :h, :]  # [B, C, H', W']

        # Soft vertical attention weights across H' for each of the 3 bands: [B, 3, H', W']
        w_attn = F.softmax(self.route_logits(x), dim=2)

        # Weighted vertical sum for each band -> [B, C, 1, W']
        top_full = (x * w_attn[:, 0:1, :, :]).sum(dim=2, keepdim=True)
        core_full = (x * w_attn[:, 1:2, :, :]).sum(dim=2, keepdim=True)
        bot_full = (x * w_attn[:, 2:3, :, :]).sum(dim=2, keepdim=True)

        top_c = self.top_proj(top_full)
        core_c = self.core_proj(core_full)
        bot_c = self.bot_proj(bot_full)

        packed = torch.cat([top_c, core_c, bot_c], dim=1)  # [B, C, 1, W']
        local = self.triband_ctx(packed)
        gate = torch.sigmoid(self.gate_proj(local))
        seq_4d = self.act(self.fuse_pw(packed + gate * local))

        if return_bands and self.aux_top_up is not None:
            t_b = self.aux_top_up(top_c).squeeze(2).transpose(1, 2)
            c_b = self.aux_core_up(core_c).squeeze(2).transpose(1, 2)
            b_b = self.aux_bot_up(bot_c).squeeze(2).transpose(1, 2)
            return seq_4d, (t_b, c_b, b_b)
        return seq_4d, None

    def fuse_for_deploy(self, strip_aux: bool = True) -> None:
        self.top_proj.fuse_for_deploy()
        self.core_proj.fuse_for_deploy()
        self.bot_proj.fuse_for_deploy()
        self.triband_ctx.fuse_for_deploy()
        self.fuse_pw.fuse_for_deploy()
        if strip_aux:
            self.aux_top_up = None
            self.aux_core_up = None
            self.aux_bot_up = None


# ---------------------------------------------------------------------------
# Stage A & B: O(W') Rep1D Sequence Mixer + Single Global 1D-RoPE Attention
# ---------------------------------------------------------------------------

class SqueezeExcite1D(nn.Module):
    """Lightweight global line-context gating in 4D [B, C, 1, W'] layout."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.act = nn.Hardswish(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1, keepdim=True)  # [B, C, 1, 1]
        gate = torch.sigmoid(self.fc2(self.act(self.fc1(s))))
        return x * gate


class Rep1DMixerBlock(nn.Module):
    """O(W') Multi-Scale Reparameterizable 1D Sequence Mixer in 4D [B, C, 1, W'] layout.

    Training: parallel k=3 + k=7 + k=15 + 1x1 + identity DWConv -> fuses into ONE 1x15 DWConv!
    At stride=4, k=15 spans 60px horizontally (~3-4 full Meetei syllables + Apun conjuncts).
    """

    def __init__(
        self,
        d_model: int = 192,
        ffn_mult: float = 2.5,
        dropout: float = 0.05,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        hidden = int(round(d_model * ffn_mult / 16)) * 16
        self.dw = RepDWConv2d(
            d_model,
            kernel_size=(1, 15),
            stride=(1, 1),
            extra_kernels=((1, 7), (1, 3)),
            use_identity=True,
        )
        self.act_dw = nn.Hardswish(inplace=True)
        self.se: Optional[SqueezeExcite1D] = SqueezeExcite1D(d_model) if use_se else None
        self.pw_mix = RepPWConv2d(d_model, d_model, num_branches=2, use_identity=False)

        self.ffn_up = RepPWConv2d(d_model, hidden, num_branches=2, use_identity=False)
        self.act_ffn = nn.Hardswish(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.ffn_down = RepPWConv2d(hidden, d_model, num_branches=2, use_identity=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act_dw(self.dw(x))
        if self.se is not None:
            h = self.se(h)
        x = x + self.pw_mix(h)
        x = x + self.ffn_down(self.drop(self.act_ffn(self.ffn_up(x))))
        return x

    def fuse_for_deploy(self) -> None:
        self.dw.fuse_for_deploy()
        self.pw_mix.fuse_for_deploy()
        self.ffn_up.fuse_for_deploy()
        self.ffn_down.fuse_for_deploy()


class Global1DRoPEAttnBlock(nn.Module):
    """Single ultra-cheap global 1D-RoPE self-attention layer on W' (~17 MMACs at W=384).

    Uses explicit MatMul + Scale + Softmax + MatMul so ONNX opset-17 + Static QDQ INT8 exports cleanly.
    """

    def __init__(
        self,
        d_model: int = 192,
        num_heads: int = 4,
        ffn_mult: float = 2.0,
        dropout: float = 0.05,
        max_w: int = 384,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        hidden = int(round(d_model * ffn_mult / 16)) * 16
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_fc1 = nn.Linear(d_model, hidden, bias=True)
        self.act = nn.Hardswish(inplace=True)
        self.ffn_fc2 = nn.Linear(hidden, d_model, bias=True)

        cos_1d, sin_1d = build_1d_rope(max_w, self.head_dim, device=torch.device("cpu"))
        self.register_buffer("cos_1d_tbl", cos_1d, persistent=False)
        self.register_buffer("sin_1d_tbl", sin_1d, persistent=False)

    def forward(self, x_4d: torch.Tensor) -> torch.Tensor:
        # x_4d: [B, C, 1, W']
        b, c, _, w = x_4d.shape
        x = x_4d.squeeze(2).transpose(1, 2)  # [B, W', C]

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, w, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        cos = self.cos_1d_tbl[:w]
        sin = self.sin_1d_tbl[:w]
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(b, w, c)
        x = x + self.drop(self.proj(attn_out))

        x = x + self.drop(self.ffn_fc2(self.drop(self.act(self.ffn_fc1(self.norm2(x))))))
        return x.transpose(1, 2).unsqueeze(2)  # [B, C, 1, W']


# ---------------------------------------------------------------------------
# Unified MayekFormer-Nano-Rep Model
# ---------------------------------------------------------------------------

@dataclass
class MayekNanoConfig:
    in_channels: int = 3
    img_height: int = 64
    d_model: int = 192
    stem_channels: Tuple[int, int, int, int] = (32, 64, 128, 192)
    axial_2d_layers: int = 1
    stage_a_layers: int = 3
    stage_b_rep_layers: int = 2
    use_global_attn: bool = True
    attn_heads: int = 4
    ffn_mult: float = 2.5
    dropout: float = 0.05
    num_domains: int = 8
    teacher_d_model: int = 384
    max_w_frames: int = 384  # Supports horizontal strip canvases up to W=1536!

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any], preset: Optional[str] = None) -> "MayekNanoConfig":
        m = dict(cfg.get("model", cfg))
        if preset and preset in cfg.get("presets", {}):
            p = cfg["presets"][preset]
            for k in (
                "d_model",
                "stem_channels",
                "axial_2d_layers",
                "stage_a_layers",
                "stage_b_rep_layers",
                "use_global_attn",
                "attn_heads",
                "ffn_mult",
                "dropout",
                "img_height",
            ):
                if k in p:
                    m[k] = p[k]
        return cls(
            in_channels=int(m.get("in_channels", 3)),
            img_height=int(m.get("img_height", 64)),
            d_model=int(m.get("d_model", 192)),
            stem_channels=tuple(int(x) for x in m.get("stem_channels", (32, 64, 128, 192))),
            axial_2d_layers=int(m.get("axial_2d_layers", 1)),
            stage_a_layers=int(m.get("stage_a_layers", 3)),
            stage_b_rep_layers=int(m.get("stage_b_rep_layers", 2)),
            use_global_attn=bool(m.get("use_global_attn", True)),
            attn_heads=int(m.get("attn_heads", 4)),
            ffn_mult=float(m.get("ffn_mult", 2.5)),
            dropout=float(m.get("dropout", 0.05)),
            num_domains=int(m.get("num_domains", 8)),
            teacher_d_model=int(m.get("teacher_d_model", 384)),
            max_w_frames=int(m.get("max_w_frames", 384)),
        )


class MayekFormerNanoRep(nn.Module):
    """Ultra-compact (~1.9M-3.5M fused params) script-native Meetei Mayek OCR model."""

    def __init__(self, config: MayekNanoConfig, vocab: MeeteiMayekVocab) -> None:
        super().__init__()
        self.config = config
        self.vocab = vocab
        self.is_fused = False

        self.stem = RepMobileStem(in_channels=config.in_channels, dims=config.stem_channels)
        if config.axial_2d_layers == 1:
            self.axial_2d: nn.Module = RepOrthographicAxialBlock2D(
                d_model=config.d_model, ffn_mult=2.0, dropout=config.dropout
            )
        else:
            self.axial_2d = nn.Sequential(
                *[
                    RepOrthographicAxialBlock2D(
                        d_model=config.d_model, ffn_mult=2.0, dropout=config.dropout
                    )
                    for _ in range(config.axial_2d_layers)
                ]
            )
        self.triband = EarlyTriBandRouter(d_model=config.d_model)

        # Stage A: Fast path (~196 MMACs) ending at Early-Exit CTC Head
        self.stage_a = nn.ModuleList(
            [
                Rep1DMixerBlock(
                    d_model=config.d_model,
                    ffn_mult=config.ffn_mult,
                    dropout=config.dropout,
                    use_se=True,
                )
                for _ in range(config.stage_a_layers)
            ]
        )
        self.early_norm = nn.LayerNorm(config.d_model)
        self.early_ctc_head = nn.Linear(config.d_model, vocab.vocab_size)

        # Stage B: Deep refinement path (only needed on hard ~10-15% lines in early-exit mode)
        stage_b_list: List[nn.Module] = [
            Rep1DMixerBlock(
                d_model=config.d_model,
                ffn_mult=config.ffn_mult,
                dropout=config.dropout,
                use_se=True,
            )
            for _ in range(config.stage_b_rep_layers)
        ]
        if config.use_global_attn:
            stage_b_list.append(
                Global1DRoPEAttnBlock(
                    d_model=config.d_model,
                    num_heads=config.attn_heads,
                    ffn_mult=2.0,
                    dropout=config.dropout,
                    max_w=config.max_w_frames,
                )
            )
        self.stage_b = nn.ModuleList(stage_b_list)
        self.final_norm = nn.LayerNorm(config.d_model)

        # Main CTC + Training-only 3-Slot Factor Aux Heads
        self.ctc_head = OrthographicCTCHead(
            d_model=config.d_model,
            vocab_size=vocab.vocab_size,
            base_vocab_size=vocab.base_vocab_size,
            cheitap_vocab_size=vocab.cheitap_vocab_size,
            mod_vocab_size=vocab.mod_vocab_size,
            dropout=config.dropout,
        )

        # Training-only GRL domain head & Teacher feature-distillation projector (0 deploy cost)
        self.grl_head: Optional[GradientReversalHead] = GradientReversalHead(
            in_channels=config.d_model,
            num_domains=config.num_domains,
        )
        self.teacher_proj: Optional[nn.Linear] = nn.Linear(
            config.d_model, config.teacher_d_model, bias=False
        )

    def forward_stage_a(
        self,
        images: torch.Tensor,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Run Stem -> 2D Axial -> EarlyTriBand -> Stage A -> Early-Exit CTC logits."""
        stem_feat = self.stem(images)  # [B, C, 4, W']
        feat_2d = self.axial_2d(stem_feat)
        seq_4d, band_feats = self.triband(feat_2d, return_bands=return_aux)
        for blk in self.stage_a:
            seq_4d = blk(seq_4d)
        h_a = self.early_norm(seq_4d.squeeze(2).transpose(1, 2))  # [B, W', C]
        early_logits = self.early_ctc_head(h_a)
        return early_logits, seq_4d, stem_feat, band_feats

    def forward_stage_b(self, seq_4d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run Stage B -> Main CTC logits and final sequence features [B, W', C]."""
        x = seq_4d
        for blk in self.stage_b:
            x = blk(x)
        h_seq = self.final_norm(x.squeeze(2).transpose(1, 2))  # [B, W', C]
        ctc_logits = self.ctc_head.main_ctc(h_seq)
        return ctc_logits, h_seq

    def forward(
        self,
        images: torch.Tensor,
        grl_lambda: float = 0.0,
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        early_logits, seq_a, stem_feat, band_feats = self.forward_stage_a(images, return_aux=return_aux)
        ctc_logits, h_seq = self.forward_stage_b(seq_a)

        out: Dict[str, torch.Tensor] = {
            "ctc_logits": ctc_logits,
            "early_ctc_logits": early_logits,
            "h_seq": h_seq,
        }
        if return_aux:
            if band_feats is not None:
                aux_out = self.ctc_head(h_seq, band_feats, return_aux=True)
                out["slot_base_logits"] = aux_out["slot_base_logits"]
                out["slot_cheitap_logits"] = aux_out["slot_cheitap_logits"]
                out["slot_mod_logits"] = aux_out["slot_mod_logits"]
            if self.teacher_proj is not None:
                out["teacher_feat_pred"] = self.teacher_proj(h_seq)
            if self.grl_head is not None and grl_lambda > 0.0:
                out["domain_logits"] = self.grl_head(stem_feat, lambd=grl_lambda)
        return out

    def fuse_for_deploy(self, strip_training_heads: bool = True) -> "MayekFormerNanoRep":
        """Collapse all multi-branch Rep blocks algebraically into single deploy convs."""
        self.eval()
        self.stem.fuse_for_deploy()
        if isinstance(self.axial_2d, nn.Sequential):
            for blk in self.axial_2d:
                blk.fuse_for_deploy()
        else:
            self.axial_2d.fuse_for_deploy()
        self.triband.fuse_for_deploy(strip_aux=strip_training_heads)
        for blk in self.stage_a:
            blk.fuse_for_deploy()
        for blk in self.stage_b:
            if hasattr(blk, "fuse_for_deploy"):
                blk.fuse_for_deploy()
        if strip_training_heads:
            self.grl_head = None
            self.teacher_proj = None
        self.is_fused = True
        return self

    def _decode_logits(
        self, logits: torch.Tensor
    ) -> Tuple[List[str], List[List[int]], List[List[float]], List[bool]]:
        probs = F.softmax(logits.float(), dim=-1)
        conf_vals, argmax_ids = probs.max(dim=-1)
        texts: List[str] = []
        token_seqs: List[List[int]] = []
        token_confs: List[List[float]] = []
        grammar_ok: List[bool] = []

        for b in range(logits.shape[0]):
            seq: List[int] = []
            confs: List[float] = []
            prev = -1
            for tid, c in zip(argmax_ids[b].tolist(), conf_vals[b].tolist()):
                if tid != prev and tid not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
                    seq.append(tid)
                    confs.append(c)
                elif tid == prev and seq and tid not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
                    confs[-1] = max(confs[-1], c)
                prev = tid
            raw_text = self.vocab.decode(seq)
            repaired = self.vocab.repair_orthotactics(raw_text)
            texts.append(repaired)
            token_seqs.append(seq)
            token_confs.append(confs)
            grammar_ok.append(raw_text == repaired and len(seq) > 0)
        return texts, token_seqs, token_confs, grammar_ok

    @torch.no_grad()
    def predict_fast_ctc(self, images: torch.Tensor) -> Tuple[List[str], List[List[int]], List[List[float]]]:
        out = self.forward(images, return_aux=False)
        texts, seqs, confs, _ = self._decode_logits(out["ctc_logits"])
        return texts, seqs, confs

    @torch.no_grad()
    def predict_early_exit(
        self,
        images: torch.Tensor,
        min_conf_threshold: float = 0.96,
    ) -> Tuple[List[str], List[float], float]:
        """Speculative Orthotactic-FSM Early-Exit inference.

        Lines whose Stage-A decoding has `min_token_conf >= min_conf_threshold` AND zero
        orthotactic violations exit immediately; only hard lines run Stage B.
        Returns `(texts, mean_confs, early_exit_rate)`.
        """
        early_logits, seq_a, _, _ = self.forward_stage_a(images, return_aux=False)
        e_texts, _, e_confs, e_valid = self._decode_logits(early_logits)

        b_size = images.shape[0]
        hard_indices: List[int] = []
        final_texts = list(e_texts)
        final_mean_confs = [
            (sum(c) / max(len(c), 1)) if c else 0.0 for c in e_confs
        ]

        for i in range(b_size):
            min_c = min(e_confs[i]) if e_confs[i] else 0.0
            if not (e_valid[i] and min_c >= min_conf_threshold):
                hard_indices.append(i)

        if hard_indices:
            hard_idx_t = torch.tensor(hard_indices, dtype=torch.long, device=images.device)
            hard_seq_a = seq_a.index_select(0, hard_idx_t)
            full_logits, _ = self.forward_stage_b(hard_seq_a)
            f_texts, _, f_confs, _ = self._decode_logits(full_logits)
            for local_i, orig_i in enumerate(hard_indices):
                final_texts[orig_i] = f_texts[local_i]
                final_mean_confs[orig_i] = (
                    sum(f_confs[local_i]) / max(len(f_confs[local_i]), 1)
                )

        exit_rate = float(b_size - len(hard_indices)) / max(b_size, 1)
        return final_texts, final_mean_confs, exit_rate

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        stage_a_deploy = (
            sum(p.numel() for p in self.stem.parameters())
            + sum(p.numel() for p in self.axial_2d.parameters())
            + sum(
                p.numel()
                for n, p in self.triband.named_parameters()
                if not n.startswith("aux_")
            )
            + sum(p.numel() for p in self.stage_a.parameters())
            + sum(p.numel() for p in self.early_norm.parameters())
            + sum(p.numel() for p in self.early_ctc_head.parameters())
        )
        full_deploy = (
            stage_a_deploy
            + sum(p.numel() for p in self.stage_b.parameters())
            + sum(p.numel() for p in self.final_norm.parameters())
            + sum(p.numel() for p in self.ctc_head.main_ctc.parameters())
        )
        return {
            "total_train": total,
            "full_deploy": full_deploy,
            "stage_a_deploy": stage_a_deploy,
        }
