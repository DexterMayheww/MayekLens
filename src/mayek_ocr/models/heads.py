"""Dual Recognition Heads & Training-Only GRL Domain Adversarial Head for MayekFormer-2D v2.

1. OrthographicCTCHead:
   - Main Unicode CTC head over fused sequence `h_seq`.
   - 3-Slot Factor Auxiliary Heads (Base, Cheitap, Modifier) using learned band-attention gates
     over (Top, Core, Bottom, Fused) so BOTH above/below diacritics AND post-base side vowels
     (ꯣ, ꯤ, ꯥ in Core) + spanning Apun bars (꯭ in Bottom) receive full supervision.

2. OrthoRefine2DDecoder (Custom Upgrade over vanilla word-level PARSeq):
   - Uses 1D-RoPE on text token positions (zero fixed max_len=25 ceiling; handles 120+ char lines).
   - Cross-attends directly over the uncollapsed 4xW' 2D encoder grid.
   - Trained with 50% CTC-corruption denoising (1 parallel pass) + 50% L2R/R2L bidirectional causal.

3. GradientReversalHead:
   - Training-only writer/domain adversarial classifier forcing style-invariant stem features
     with 0 inference cost.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mayek_ocr.models.backbone_2d import SwiGLU, apply_rope, build_1d_rope
from mayek_ocr.unicode_grammar import PAD_ID


class _GRLFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GRLFunction.apply(x, lambd)


class GradientReversalHead(nn.Module):
    """Training-only writer/domain classifier behind a Gradient Reversal Layer."""

    def __init__(self, in_channels: int = 384, num_domains: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_channels, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(192, num_domains),
        )

    def forward(self, stem_feat: torch.Tensor, lambd: float = 0.2) -> torch.Tensor:
        rev = grad_reverse(stem_feat, lambd)
        return self.net(rev)


class _BandGatedSlotHead(nn.Module):
    """Auxiliary CTC head that learns how to weight (Top, Core, Bottom, Fused) per column."""

    def __init__(self, d_model: int, out_classes: int) -> None:
        super().__init__()
        self.band_weights = nn.Parameter(torch.zeros(4))
        self.proj = nn.Linear(d_model, out_classes)

    def forward(
        self,
        top_b: torch.Tensor,
        core_b: torch.Tensor,
        bot_b: torch.Tensor,
        fused: torch.Tensor,
    ) -> torch.Tensor:
        w = F.softmax(self.band_weights, dim=0)
        mix = w[0] * top_b + w[1] * core_b + w[2] * bot_b + w[3] * fused
        return self.proj(mix)


class OrthographicCTCHead(nn.Module):
    """Head A: Main Unicode CTC + 3-Slot Orthographic Factor Auxiliary Heads."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        base_vocab_size: int,
        cheitap_vocab_size: int,
        mod_vocab_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.main_ctc = nn.Linear(d_model, vocab_size)
        self.slot_base = _BandGatedSlotHead(d_model, base_vocab_size)
        self.slot_cheitap = _BandGatedSlotHead(d_model, cheitap_vocab_size)
        self.slot_mod = _BandGatedSlotHead(d_model, mod_vocab_size)

    def forward(
        self,
        h_seq: torch.Tensor,
        band_feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {"ctc_logits": self.main_ctc(self.drop(h_seq))}
        if return_aux:
            top_b, core_b, bot_b = band_feats
            out["slot_base_logits"] = self.slot_base(top_b, core_b, bot_b, h_seq)
            out["slot_cheitap_logits"] = self.slot_cheitap(top_b, core_b, bot_b, h_seq)
            out["slot_mod_logits"] = self.slot_mod(top_b, core_b, bot_b, h_seq)
        return out


class OrthoRefineLayer(nn.Module):
    """Single cross-attention refinement layer with 1D-RoPE self-attention + 2D memory cross-attention."""

    def __init__(self, d_model: int = 384, num_heads: int = 6, ffn_mult: float = 2.6667, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.drop_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.self_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, d_model * 2, bias=False)
        self.cross_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_mult=ffn_mult, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        cos_1d: torch.Tensor,
        sin_1d: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, l, c = x.shape
        m = memory.shape[1]

        # 1. Self-Attention with 1D-RoPE (bidirectional for denoising, or causal L2R/R2L)
        h = self.norm1(x)
        qkv = self.self_qkv(h).view(b, l, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos_1d, sin_1d)
        k = apply_rope(k.transpose(1, 2), cos_1d, sin_1d)
        v = v.transpose(1, 2)

        sa = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop_p if self.training else 0.0
        )
        x = x + self.drop(self.self_proj(sa.transpose(1, 2).contiguous().view(b, l, c)))

        # 2. Cross-Attention directly over full uncollapsed 4xW' 2D encoder grid
        h2 = self.norm2(x)
        cq = self.cross_q(h2).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        ckv = self.cross_kv(memory).view(b, m, 2, self.num_heads, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        ca = F.scaled_dot_product_attention(
            cq,
            ck.transpose(1, 2),
            cv.transpose(1, 2),
            dropout_p=self.drop_p if self.training else 0.0,
        )
        x = x + self.drop(self.cross_proj(ca.transpose(1, 2).contiguous().view(b, l, c)))

        # 3. SwiGLU FFN
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


class OrthoRefine2DDecoder(nn.Module):
    """Head B: RoPE-based Non-Autoregressive Denoising + Bidirectional Cross-Attention Refiner."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        num_layers: int = 2,
        num_heads: int = 6,
        ffn_mult: float = 2.6667,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                OrthoRefineLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    @staticmethod
    def _make_attention_mask(
        seq_len: int,
        mode: str,
        pad_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Build boolean/additive SDPA mask [B, 1, L, L] where True = allowed to attend."""
        if mode == "bidirectional":
            base = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        elif mode == "causal_l2r":
            base = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        elif mode == "causal_r2l":
            base = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        else:
            raise ValueError(f"Unknown refine mode: {mode}")

        if pad_mask is None:
            return base.unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]

        # pad_mask: [B, L] True where token is NOT pad
        key_valid = pad_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        combined = base.unsqueeze(0).unsqueeze(0) & key_valid
        # Prevent all-False rows (padding queries) from producing NaN in softmax
        eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        return combined | eye

    def forward(
        self,
        token_ids: torch.Tensor,
        grid_2d: torch.Tensor,
        mode: str = "bidirectional",
    ) -> torch.Tensor:
        """Args:
            token_ids: [B, L] (masked CTC draft, or shifted targets for causal passes)
            grid_2d:   [B, H', W', C] uncollapsed 2D visual encoder grid
            mode:      'bidirectional' (denoising/refinement), 'causal_l2r', or 'causal_r2l'
        Returns:
            logits:    [B, L, vocab_size]
        """
        b, l = token_ids.shape
        memory = grid_2d.reshape(b, -1, self.d_model)  # [B, 4*W', C]
        cos_1d, sin_1d = build_1d_rope(l, self.head_dim, device=token_ids.device)
        pad_mask = token_ids.ne(PAD_ID)
        attn_mask = self._make_attention_mask(l, mode=mode, pad_mask=pad_mask, device=token_ids.device)

        x = self.drop(self.token_embed(token_ids))
        for layer in self.layers:
            x = layer(x, memory, cos_1d, sin_1d, attn_mask=attn_mask)

        return self.lm_head(self.final_norm(x))
