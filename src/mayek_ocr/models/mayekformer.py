"""Unified MayekFormer-2D v2 Model (~21M params total, ~16M in fast_ctc mode).

Combines:
- Zero-Init Residual TPS Rectifier (toggleable / identity-warmed)
- IBN Multi-Scale Stem -> 4x(W/4) Grid
- 6x MayekAxialMixer (3x3 + 3x1 + 1x5 DWConv + Anisotropic 2D-RoPE SDPA + SwiGLU)
- Soft-Band Vertical Attention Router + TriBand Cross-Gating
- Head A: Orthographic CTC + 3-Slot Factor Aux Heads
- Head B: OrthoRefine-2D (1D/2D-RoPE Parallel Denoising + Bidirectional Cross-Attention)
- Training-Only GRL Writer/Domain Adversarial Head
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mayek_ocr.models.backbone_2d import MayekFormer2DEncoder
from mayek_ocr.models.heads import GradientReversalHead, OrthographicCTCHead, OrthoRefine2DDecoder
from mayek_ocr.models.tps_rectifier import ZeroInitTPSRectifier
from mayek_ocr.models.triband_fusion import TriBandCrossGating
from mayek_ocr.unicode_grammar import BLANK_ID, BOS_ID, EOS_ID, MASK_ID, PAD_ID, MeeteiMayekVocab


@dataclass
class MayekFormerConfig:
    in_channels: int = 3
    img_height: int = 64
    d_model: int = 384
    stem_channels: Tuple[int, int, int, int] = (64, 128, 256, 384)
    encoder_layers: int = 6
    encoder_heads: int = 6
    ffn_mult: float = 2.6667
    dropout: float = 0.1
    use_tps: bool = False
    tps_num_fiducials: int = 16
    decoder_layers: int = 2
    decoder_heads: int = 6
    max_decode_len: int = 160
    num_domains: int = 8

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any], preset: Optional[str] = None) -> "MayekFormerConfig":
        m = dict(cfg.get("model", cfg))
        if preset and preset in cfg.get("presets", {}):
            p = cfg["presets"][preset]
            if "use_tps" in p:
                m["use_tps"] = p["use_tps"]
        return cls(
            in_channels=int(m.get("in_channels", 3)),
            img_height=int(m.get("img_height", 64)),
            d_model=int(m.get("d_model", 384)),
            stem_channels=tuple(m.get("stem_channels", (64, 128, 256, 384))),
            encoder_layers=int(m.get("encoder_layers", 6)),
            encoder_heads=int(m.get("encoder_heads", 6)),
            ffn_mult=float(m.get("ffn_mult", 2.6667)),
            dropout=float(m.get("dropout", 0.1)),
            use_tps=bool(m.get("use_tps", False)),
            tps_num_fiducials=int(m.get("tps_num_fiducials", 16)),
            decoder_layers=int(m.get("decoder_layers", 2)),
            decoder_heads=int(m.get("decoder_heads", 6)),
            max_decode_len=int(m.get("max_decode_len", 160)),
            num_domains=int(m.get("num_domains", 8)),
        )


class MayekFormer2D(nn.Module):
    """Script-native 2D Meetei Mayek OCR architecture."""

    def __init__(self, config: MayekFormerConfig, vocab: MeeteiMayekVocab) -> None:
        super().__init__()
        self.config = config
        self.vocab = vocab

        self.tps: Optional[ZeroInitTPSRectifier] = (
            ZeroInitTPSRectifier(
                in_channels=config.in_channels,
                num_fiducials=config.tps_num_fiducials,
            )
            if config.use_tps
            else None
        )

        self.encoder = MayekFormer2DEncoder(
            in_channels=config.in_channels,
            stem_channels=config.stem_channels,
            num_layers=config.encoder_layers,
            num_heads=config.encoder_heads,
            ffn_mult=config.ffn_mult,
            dropout=config.dropout,
        )

        self.triband = TriBandCrossGating(d_model=config.d_model, dropout=config.dropout)

        self.ctc_head = OrthographicCTCHead(
            d_model=config.d_model,
            vocab_size=vocab.vocab_size,
            base_vocab_size=vocab.base_vocab_size,
            cheitap_vocab_size=vocab.cheitap_vocab_size,
            mod_vocab_size=vocab.mod_vocab_size,
            dropout=config.dropout,
        )

        self.refine_decoder = OrthoRefine2DDecoder(
            vocab_size=vocab.vocab_size,
            d_model=config.d_model,
            num_layers=config.decoder_layers,
            num_heads=config.decoder_heads,
            ffn_mult=config.ffn_mult,
            dropout=config.dropout,
        )

        self.grl_head = GradientReversalHead(
            in_channels=config.d_model,
            num_domains=config.num_domains,
        )

    def encode_visual(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run optional TPS + 2D visual encoder. Returns (stem_feat, grid_2d, tps_reg_loss)."""
        if self.tps is not None:
            images, tps_reg = self.tps(images)
        else:
            tps_reg = images.new_zeros(())
        stem_feat, grid_2d = self.encoder(images)
        return stem_feat, grid_2d, tps_reg

    def forward(
        self,
        images: torch.Tensor,
        refine_input_ids: Optional[torch.Tensor] = None,
        refine_mode: str = "bidirectional",
        grl_lambda: float = 0.0,
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        stem_feat, grid_2d, tps_reg = self.encode_visual(images)
        h_seq, band_feats = self.triband(grid_2d)

        outputs = self.ctc_head(h_seq, band_feats, return_aux=return_aux)
        outputs["tps_reg_loss"] = tps_reg
        outputs["grid_2d"] = grid_2d

        if refine_input_ids is not None:
            outputs["refine_logits"] = self.refine_decoder(
                refine_input_ids, grid_2d, mode=refine_mode
            )

        if return_aux and grl_lambda > 0.0:
            outputs["domain_logits"] = self.grl_head(stem_feat, lambd=grl_lambda)

        return outputs

    @torch.no_grad()
    def predict_fast_ctc(self, images: torch.Tensor) -> Tuple[List[str], List[List[int]], List[List[float]]]:
        """Fast live-camera inference path (<8 ms/line on L4): skips OrthoRefine-2D & GRL."""
        _, grid_2d, _ = self.encode_visual(images)
        h_seq, band_feats = self.triband(grid_2d)
        logits = self.ctc_head(h_seq, band_feats, return_aux=False)["ctc_logits"]  # [B, W', V]
        probs = F.softmax(logits.float(), dim=-1)
        conf_vals, argmax_ids = probs.max(dim=-1)  # [B, W']

        texts: List[str] = []
        token_seqs: List[List[int]] = []
        token_confs: List[List[float]] = []

        for b in range(images.shape[0]):
            raw_ids = argmax_ids[b].tolist()
            raw_confs = conf_vals[b].tolist()
            seq: List[int] = []
            confs: List[float] = []
            prev = -1
            for tid, c in zip(raw_ids, raw_confs):
                if tid != prev and tid not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
                    seq.append(tid)
                    confs.append(c)
                elif tid == prev and seq and tid not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
                    # Keep highest peak confidence within a CTC run
                    confs[-1] = max(confs[-1], c)
                prev = tid
            text = self.vocab.repair_orthotactics(self.vocab.decode(seq))
            texts.append(text)
            token_seqs.append(seq)
            token_confs.append(confs)
        return texts, token_seqs, token_confs

    @torch.no_grad()
    def predict_ultra_refine(
        self,
        images: torch.Tensor,
        conf_threshold: float = 0.85,
        max_passes: int = 2,
    ) -> Tuple[List[str], List[float]]:
        """Ultra-accuracy mode: CTC draft -> parallel OrthoRefine-2D refinement over 4xW' 2D grid."""
        _, grid_2d, _ = self.encode_visual(images)
        h_seq, band_feats = self.triband(grid_2d)
        ctc_logits = self.ctc_head(h_seq, band_feats, return_aux=False)["ctc_logits"]
        probs = F.softmax(ctc_logits.float(), dim=-1)
        conf_vals, argmax_ids = probs.max(dim=-1)

        b_size = images.shape[0]
        drafts: List[List[int]] = []
        draft_confs: List[List[float]] = []
        for b in range(b_size):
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
            drafts.append(seq[: self.config.max_decode_len - 2])
            draft_confs.append(confs[: self.config.max_decode_len - 2])

        max_len = max((len(s) for s in drafts), default=0)
        if max_len == 0:
            return [""] * b_size, [0.0] * b_size

        # Build padded draft tensor [B, max_len + 2] with <bos> ... <eos>
        cur_ids = torch.full((b_size, max_len + 2), PAD_ID, dtype=torch.long, device=images.device)
        cur_confs = torch.ones((b_size, max_len + 2), dtype=torch.float32, device=images.device)
        cur_ids[:, 0] = BOS_ID
        for b, (seq, confs) in enumerate(zip(drafts, draft_confs)):
            if seq:
                cur_ids[b, 1 : 1 + len(seq)] = torch.tensor(seq, dtype=torch.long, device=images.device)
                cur_confs[b, 1 : 1 + len(seq)] = torch.tensor(confs, dtype=torch.float32, device=images.device)
            cur_ids[b, 1 + len(seq)] = EOS_ID

        # Parallel iterative refinement on low-confidence tokens
        for _ in range(max_passes):
            is_content = cur_ids.ne(PAD_ID) & cur_ids.ne(BOS_ID) & cur_ids.ne(EOS_ID)
            low_conf = is_content & (cur_confs < conf_threshold)
            if not bool(low_conf.any()):
                break
            masked_in = cur_ids.clone()
            masked_in[low_conf] = MASK_ID
            ref_logits = self.refine_decoder(masked_in, grid_2d, mode="bidirectional")
            ref_probs = F.softmax(ref_logits.float(), dim=-1)
            new_confs, new_ids = ref_probs.max(dim=-1)
            cur_ids = torch.where(low_conf, new_ids, cur_ids)
            cur_confs = torch.where(low_conf, new_confs, cur_confs)

        final_texts: List[str] = []
        mean_confs: List[float] = []
        for b in range(b_size):
            ids_b = cur_ids[b].tolist()
            confs_b = cur_confs[b].tolist()
            clean_ids: List[int] = []
            clean_confs: List[float] = []
            for tid, c in zip(ids_b[1:], confs_b[1:]):
                if tid == EOS_ID or tid == PAD_ID:
                    break
                if tid not in (BLANK_ID, BOS_ID, MASK_ID):
                    clean_ids.append(tid)
                    clean_confs.append(c)
            text = self.vocab.repair_orthotactics(self.vocab.decode(clean_ids))
            final_texts.append(text)
            mean_confs.append(sum(clean_confs) / max(len(clean_confs), 1))
        return final_texts, mean_confs

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        fast_ctc = (
            sum(p.numel() for p in self.encoder.parameters())
            + sum(p.numel() for p in self.triband.parameters())
            + sum(p.numel() for p in self.ctc_head.main_ctc.parameters())
            + (sum(p.numel() for p in self.tps.parameters()) if self.tps is not None else 0)
        )
        return {"total": total, "fast_ctc": fast_ctc}
