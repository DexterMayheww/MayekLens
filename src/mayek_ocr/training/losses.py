"""Multi-Task Orthographic Loss for MayekFormer-2D v2.

L_total = w_refine * L_ortho_refine
        + w_ctc * L_ctc_main
        + w_slots * (L_slot_base + L_slot_cheitap + L_slot_mod)
        + w_grl * L_domain_adv
        + w_tps_reg * L_tps_reg

All CTC losses run in FP32 (`zero_infinity=True`) for rock-solid BF16 (L4) & FP16 (T4) stability.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mayek_ocr.unicode_grammar import BLANK_ID, BOS_ID, EOS_ID, MASK_ID, PAD_ID, MeeteiMayekVocab

# Visually confusable Meetei Mayek glyph neighborhoods for OrthoRefine-2D denoising supervision.
# Each list has length 4 so sampling is 100% vectorized on GPU with zero CPU sync.
VISUAL_CONFUSABLE_NEIGHBORS: Dict[str, Tuple[str, str, str, str]] = {
    "\uabc7": ("\uabc8", "\uabcb", "\uabd7", "\uabca"),  # ꯇ -> ꯈ, ꯋ, ꯗ, ꯊ
    "\uabc8": ("\uabc7", "\uabcb", "\uabca", "\uabc7"),  # ꯈ -> ꯇ, ꯋ, ꯊ, ꯇ
    "\uabcb": ("\uabc7", "\uabc8", "\uabd7", "\uabc7"),  # ꯋ -> ꯇ, ꯈ, ꯗ, ꯇ
    "\uabd7": ("\uabc7", "\uabcb", "\uabc8", "\uabca"),  # ꯗ -> ꯇ, ꯋ, ꯈ, ꯊ
    "\uabca": ("\uabc7", "\uabc8", "\uabd7", "\uabc7"),  # ꯊ -> ꯇ, ꯈ, ꯗ, ꯇ
    "\uabdc": ("\uabe0", "\uabdd", "\uabdf", "\uabdb"),  # ꯜ -> ꯠ, ꯝ, ꯟ, ꯛ
    "\uabe0": ("\uabdc", "\uabdb", "\uabde", "\uabdc"),  # ꯠ -> ꯜ, ꯛ, ꯞ, ꯜ
    "\uabdd": ("\uabdc", "\uabdf", "\uabde", "\uabdc"),  # ꯝ -> ꯜ, ꯟ, ꯞ, ꯜ
    "\uabdf": ("\uabdc", "\uabdd", "\uabe1", "\uabdc"),  # ꯟ -> ꯜ, ꯝ, ꯡ, ꯜ
}


class MayekMultiTaskLoss(nn.Module):
    def __init__(
        self,
        vocab: MeeteiMayekVocab,
        w_refine: float = 1.0,
        w_ctc: float = 0.6,
        w_slots: float = 0.25,
        w_grl: float = 1.0,
        w_tps_reg: float = 0.05,
        label_smoothing: float = 0.05,
        diacritic_weight: float = 1.5,
        mask_prob_min: float = 0.15,
        mask_prob_max: float = 0.35,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.w_refine = w_refine
        self.w_ctc = w_ctc
        self.w_slots = w_slots
        self.w_grl = w_grl
        self.w_tps_reg = w_tps_reg
        self.label_smoothing = label_smoothing
        self.mask_prob_min = mask_prob_min
        self.mask_prob_max = mask_prob_max

        self.ctc_loss = nn.CTCLoss(blank=BLANK_ID, reduction="mean", zero_infinity=True)

        # Up-weight Cheitap/Nung/Lum/Apun tokens in OrthoRefine-2D CE loss
        weights = torch.ones(vocab.vocab_size, dtype=torch.float32)
        for tid in vocab.diacritic_ids:
            weights[tid] = diacritic_weight
        self.register_buffer("token_weights", weights)

        diac_mask = torch.zeros(vocab.vocab_size, dtype=torch.bool)
        for tid in vocab.diacritic_ids:
            diac_mask[tid] = True
        self.register_buffer("diacritic_mask", diac_mask)

        # Precomputed GPU lookup table for visual-confusable substitutions in OrthoRefine-2D
        conf_tbl = torch.zeros((vocab.vocab_size, 4), dtype=torch.long)
        has_conf = torch.zeros(vocab.vocab_size, dtype=torch.bool)
        for ch, nbrs in VISUAL_CONFUSABLE_NEIGHBORS.items():
            tid = vocab.token_to_id.get(ch)
            if tid is None:
                continue
            n_ids = [vocab.token_to_id.get(nc, tid) for nc in nbrs]
            conf_tbl[tid] = torch.tensor(n_ids, dtype=torch.long)
            has_conf[tid] = True
        self.register_buffer("confusable_table", conf_tbl)
        self.register_buffer("has_confusable", has_conf)

    def _safe_ctc(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute FP32 CTC loss safely over batch items with 0 < target_len <= T."""
        b, t_len, _ = logits.shape
        valid = (target_lengths > 0) & (target_lengths <= t_len)
        if not bool(valid.any()):
            return logits.new_zeros((), dtype=torch.float32)

        # Slice flat targets to valid items only
        offsets = torch.cat([target_lengths.new_zeros(1), target_lengths.cumsum(0)])
        valid_idxs = torch.where(valid)[0]
        sel_targets = torch.cat([targets[offsets[i] : offsets[i + 1]] for i in valid_idxs], dim=0)
        sel_lengths = target_lengths[valid_idxs]
        sel_logits = logits[valid_idxs]  # [Bv, T, V]

        log_probs = F.log_softmax(sel_logits.float(), dim=-1).transpose(0, 1)  # [T, Bv, V]
        in_lengths = torch.full((sel_logits.shape[0],), t_len, dtype=torch.long, device=logits.device)
        return self.ctc_loss(log_probs, sel_targets, in_lengths, sel_lengths)

    def make_refine_inputs(
        self,
        seq_ids: torch.Tensor,
        step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, str, Optional[torch.Tensor]]:
        """Alternate cleanly between 50% CTC-like Masked Denoising & 50% L2R/R2L Causal training.

        Returns:
            (refine_in, refine_targets, mode, loss_mask)
        """
        device = seq_ids.device
        mode_bucket = step % 4

        if mode_bucket in (0, 2):
            # 50% Bidirectional Cloze/Denoising (biased toward masking diacritics!)
            is_content = seq_ids.ne(PAD_ID) & seq_ids.ne(BOS_ID) & seq_ids.ne(EOS_ID)
            base_p = float(torch.empty(1).uniform_(self.mask_prob_min, self.mask_prob_max).item())
            is_diac = self.diacritic_mask[seq_ids]
            # Mask diacritics 1.5x more often so OrthoRefine-2D masters tiny marks
            probs = torch.where(is_diac, torch.full_like(seq_ids, min(0.60, base_p * 1.5), dtype=torch.float32), torch.full_like(seq_ids, base_p, dtype=torch.float32))
            rand = torch.rand(seq_ids.shape, device=device)
            mask = is_content & (rand < probs)
            # Guarantee at least 1 masked token per sequence when content exists
            empty_rows = is_content.any(dim=1) & (~mask.any(dim=1))
            if bool(empty_rows.any()):
                first_pos = is_content[empty_rows].float().argmax(dim=1)
                mask[empty_rows, first_pos] = True

            corrupted = seq_ids.clone()
            # 85% [MASK], 15% substitution (50% visual-confusable neighbor when available, 50% uniform random)
            sub_rand = torch.rand(seq_ids.shape, device=device)
            use_mask = mask & (sub_rand < 0.85)
            use_sub = mask & (sub_rand >= 0.85)
            corrupted[use_mask] = MASK_ID
            if bool(use_sub.any()):
                rand_toks = torch.randint(5, self.vocab.vocab_size, seq_ids.shape, device=device)
                conf_pick = torch.randint(0, self.confusable_table.shape[1], seq_ids.shape, device=device)
                conf_toks = self.confusable_table[seq_ids, conf_pick]
                use_conf = self.has_confusable[seq_ids] & (torch.rand(seq_ids.shape, device=device) < 0.50)
                sub_toks = torch.where(use_conf, conf_toks, rand_toks)
                corrupted[use_sub] = sub_toks[use_sub]
            return corrupted, seq_ids, "bidirectional", mask

        if mode_bucket == 1:
            # 25% Left-to-Right causal next-token prediction
            return seq_ids[:, :-1], seq_ids[:, 1:], "causal_l2r", None

        # 25% Right-to-Left causal previous-token prediction (reversing content order cleanly)
        return seq_ids[:, 1:], seq_ids[:, :-1], "causal_r2l", None

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
        refine_targets: torch.Tensor,
        refine_loss_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_ctc = self._safe_ctc(outputs["ctc_logits"], batch["ctc_targets"], batch["ctc_lengths"])

        l_base = self._safe_ctc(outputs["slot_base_logits"], batch["base_targets"], batch["base_lengths"])
        l_cheitap = self._safe_ctc(outputs["slot_cheitap_logits"], batch["cheitap_targets"], batch["cheitap_lengths"])
        l_mod = self._safe_ctc(outputs["slot_mod_logits"], batch["mod_targets"], batch["mod_lengths"])
        l_slots = (l_base + l_cheitap + l_mod) / 3.0

        # OrthoRefine-2D weighted cross-entropy
        ref_logits = outputs["refine_logits"].float()  # [B, L, V]
        if refine_loss_mask is not None and bool(refine_loss_mask.any()):
            # Focus 80% on corrupted/masked positions + 20% on unmasked identity preservation
            ce_all = F.cross_entropy(
                ref_logits.reshape(-1, ref_logits.shape[-1]),
                refine_targets.reshape(-1),
                weight=self.token_weights,
                ignore_index=PAD_ID,
                label_smoothing=self.label_smoothing,
                reduction="none",
            ).view_as(refine_targets)
            valid = refine_targets.ne(PAD_ID)
            m_pos = refine_loss_mask & valid
            u_pos = (~refine_loss_mask) & valid
            l_masked = ce_all[m_pos].mean() if bool(m_pos.any()) else ce_all.new_zeros(())
            l_unmasked = ce_all[u_pos].mean() if bool(u_pos.any()) else ce_all.new_zeros(())
            l_refine = 0.8 * l_masked + 0.2 * l_unmasked
        else:
            l_refine = F.cross_entropy(
                ref_logits.reshape(-1, ref_logits.shape[-1]),
                refine_targets.reshape(-1),
                weight=self.token_weights,
                ignore_index=PAD_ID,
                label_smoothing=self.label_smoothing,
            )

        l_grl = (
            F.cross_entropy(outputs["domain_logits"].float(), batch["domain_ids"])
            if "domain_logits" in outputs
            else l_ctc.new_zeros(())
        )
        l_tps = outputs["tps_reg_loss"].float()

        total = (
            self.w_refine * l_refine
            + self.w_ctc * l_ctc
            + self.w_slots * l_slots
            + self.w_grl * l_grl
            + self.w_tps_reg * l_tps
        )

        metrics = {
            "loss": float(total.detach().item()),
            "l_refine": float(l_refine.detach().item()),
            "l_ctc": float(l_ctc.detach().item()),
            "l_slots": float(l_slots.detach().item()),
            "l_grl": float(l_grl.detach().item()),
            "l_tps": float(l_tps.detach().item()),
        }
        return total, metrics
