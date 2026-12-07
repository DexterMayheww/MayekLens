"""Multi-Level Knowledge Distillation Trainer: MayekFormer-2D v2.2 Teacher -> MayekFormer-Nano-Rep Student.

Transfers the 21.85M teacher's orthographic precision into the ~1.9M fused student via:
1. Ground-Truth CTC supervision on BOTH Main (Stage B) and Early-Exit (Stage A) heads
2. Frame-Aligned CTC Logit KL-Divergence (T=2.0) from teacher -> student Main & Early heads
3. Tri-Band Feature Cosine Alignment (student projected h_seq -> teacher TriBand h_seq)
4. 3-Slot Orthographic Factor Aux CTC heads (Base, Cheitap, Modifier) + GRL domain invariance
5. Automatic AMP (BF16 on L4/A100, FP16+GradScaler on T4) and full checkpoint resume support
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from mayek_ocr.data.dataset import BucketBatchSampler, MeeteiLineDataset, collate_mayek_batch
from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.models.mayekformer_nano import MayekFormerNanoRep, MayekNanoConfig
from mayek_ocr.training.decode import compute_ocr_metrics
from mayek_ocr.training.train import detect_amp_settings
from mayek_ocr.unicode_grammar import BLANK_ID, MeeteiMayekVocab


class MayekDistillationLoss(nn.Module):
    """Multi-level CTC + Logit KL + Tri-Band Feature Cosine + 3-Slot Aux + GRL loss."""

    def __init__(
        self,
        w_ctc_main: float = 1.0,
        w_ctc_early: float = 0.40,
        w_kd_main: float = 1.50,
        w_kd_early: float = 0.60,
        w_feat_align: float = 0.50,
        w_slots: float = 0.25,
        w_grl: float = 0.20,
        kd_temperature: float = 2.0,
    ) -> None:
        super().__init__()
        self.w_ctc_main = w_ctc_main
        self.w_ctc_early = w_ctc_early
        self.w_kd_main = w_kd_main
        self.w_kd_early = w_kd_early
        self.w_feat_align = w_feat_align
        self.w_slots = w_slots
        self.w_grl = w_grl
        self.temperature = kd_temperature
        self.ctc_loss = nn.CTCLoss(blank=BLANK_ID, reduction="mean", zero_infinity=True)

    def _safe_ctc(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        b, t_len, _ = logits.shape
        valid = (target_lengths > 0) & (target_lengths <= t_len)
        if not bool(valid.any()):
            return logits.new_zeros((), dtype=torch.float32)

        offsets = torch.cat([target_lengths.new_zeros(1), target_lengths.cumsum(0)])
        valid_idxs = torch.where(valid)[0]
        sel_targets = torch.cat([targets[offsets[i] : offsets[i + 1]] for i in valid_idxs], dim=0)
        sel_lengths = target_lengths[valid_idxs]
        sel_logits = logits[valid_idxs]

        log_probs = F.log_softmax(sel_logits.float(), dim=-1).transpose(0, 1)
        in_lengths = torch.full((sel_logits.shape[0],), t_len, dtype=torch.long, device=logits.device)
        return self.ctc_loss(log_probs, sel_targets, in_lengths, sel_lengths)

    def _frame_kl(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        """Frame-aligned KL(teacher || student) over [B, T, V] in FP32."""
        t = self.temperature
        s_lp = F.log_softmax(student_logits.float() / t, dim=-1)
        t_p = F.softmax(teacher_logits.float() / t, dim=-1)
        # Mean over B*T frames so scale is invariant to sequence width
        kl = F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1).mean()
        return kl * (t * t)

    def forward(
        self,
        student_out: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
        teacher_logits: Optional[torch.Tensor] = None,
        teacher_h_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_ctc_main = self._safe_ctc(student_out["ctc_logits"], batch["ctc_targets"], batch["ctc_lengths"])
        l_ctc_early = self._safe_ctc(
            student_out["early_ctc_logits"], batch["ctc_targets"], batch["ctc_lengths"]
        )

        if "slot_base_logits" in student_out:
            l_base = self._safe_ctc(
                student_out["slot_base_logits"], batch["base_targets"], batch["base_lengths"]
            )
            l_cheitap = self._safe_ctc(
                student_out["slot_cheitap_logits"], batch["cheitap_targets"], batch["cheitap_lengths"]
            )
            l_mod = self._safe_ctc(
                student_out["slot_mod_logits"], batch["mod_targets"], batch["mod_lengths"]
            )
            l_slots = (l_base + l_cheitap + l_mod) / 3.0
        else:
            l_slots = l_ctc_main.new_zeros(())

        if teacher_logits is not None:
            l_kd_main = self._frame_kl(student_out["ctc_logits"], teacher_logits)
            l_kd_early = self._frame_kl(student_out["early_ctc_logits"], teacher_logits)
        else:
            l_kd_main = l_ctc_main.new_zeros(())
            l_kd_early = l_ctc_main.new_zeros(())

        if teacher_h_seq is not None and "teacher_feat_pred" in student_out:
            s_feat = F.normalize(student_out["teacher_feat_pred"].float(), dim=-1)
            t_feat = F.normalize(teacher_h_seq.float(), dim=-1)
            l_feat = (1.0 - (s_feat * t_feat).sum(dim=-1)).mean()
        else:
            l_feat = l_ctc_main.new_zeros(())

        l_grl = (
            F.cross_entropy(student_out["domain_logits"].float(), batch["domain_ids"])
            if "domain_logits" in student_out
            else l_ctc_main.new_zeros(())
        )

        total = (
            self.w_ctc_main * l_ctc_main
            + self.w_ctc_early * l_ctc_early
            + self.w_kd_main * l_kd_main
            + self.w_kd_early * l_kd_early
            + self.w_feat_align * l_feat
            + self.w_slots * l_slots
            + self.w_grl * l_grl
        )

        metrics = {
            "loss": float(total.detach().item()),
            "l_ctc_main": float(l_ctc_main.detach().item()),
            "l_ctc_early": float(l_ctc_early.detach().item()),
            "l_kd_main": float(l_kd_main.detach().item()),
            "l_feat": float(l_feat.detach().item()),
        }
        return total, metrics


@torch.no_grad()
def teacher_forward_fast(
    teacher: MayekFormer2D,
    images: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run frozen teacher fast path returning `(ctc_logits [B, W', V], h_seq [B, W', 384])`."""
    _, grid_2d, _ = teacher.encode_visual(images)
    h_seq, _ = teacher.triband(grid_2d)
    ctc_logits = teacher.ctc_head.main_ctc(h_seq)
    return ctc_logits, h_seq


@torch.no_grad()
def evaluate_nano(
    model: MayekFormerNanoRep,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    early_conf_threshold: float = 0.96,
) -> Dict[str, float]:
    model.eval()
    main_preds, early_exit_preds, stage_a_preds, targets = [], [], [], []
    exit_weighted_sum = 0.0
    total_items = 0

    for batch in val_loader:
        images = batch["images"].to(device, non_blocking=True)
        b_n = images.shape[0]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            p_main, _, _ = model.predict_fast_ctc(images)
            p_ee, _, ee_rate = model.predict_early_exit(images, min_conf_threshold=early_conf_threshold)
            e_logits, _, _, _ = model.forward_stage_a(images, return_aux=False)
            p_sa, _, _, _ = model._decode_logits(e_logits)

        main_preds.extend(p_main)
        early_exit_preds.extend(p_ee)
        stage_a_preds.extend(p_sa)
        targets.extend(batch["texts"])
        exit_weighted_sum += ee_rate * b_n
        total_items += b_n

    m_main = compute_ocr_metrics(main_preds, targets)
    m_ee = compute_ocr_metrics(early_exit_preds, targets)
    m_sa = compute_ocr_metrics(stage_a_preds, targets)

    res: Dict[str, float] = {f"ctc_{k}": v for k, v in m_main.items()}
    res.update({f"early_exit_{k}": v for k, v in m_ee.items()})
    res["stage_a_char_acc"] = m_sa["char_acc"]
    res["stage_a_diacritic_er"] = m_sa["diacritic_er"]
    res["early_exit_rate"] = exit_weighted_sum / max(total_items, 1)
    return res


def train_distill(
    nano_config_path: Path,
    preset: str,
    train_manifest: Path,
    val_manifest: Path,
    out_dir: Path,
    teacher_ckpt: Optional[Path] = None,
    teacher_config_path: Path = Path("configs/mayekformer_2d.yaml"),
    teacher_preset: str = "phase1_v21",
    resume_ckpt: Optional[Path] = None,
    init_from_ckpt: Optional[Path] = None,
    epochs_override: Optional[int] = None,
    lr_override: Optional[float] = None,
    extra_train_manifests: Sequence[Path] = (),
) -> Path:
    cfg: Dict[str, Any] = yaml.safe_load(nano_config_path.read_text(encoding="utf-8"))
    p_cfg = cfg["presets"][preset]
    d_cfg = cfg["distillation"]
    m_cfg_raw = cfg["model"]

    vocab = MeeteiMayekVocab()
    nano_cfg = MayekNanoConfig.from_dict(cfg, preset=preset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp, amp_dtype, use_scaler = detect_amp_settings(device)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[distill_nano] Device={gpu_name} | AMP={use_amp} ({amp_dtype}) | Preset={preset}")

    train_ds = MeeteiLineDataset(
        train_manifest,
        vocab=vocab,
        target_height=nano_cfg.img_height,
        width_buckets=m_cfg_raw["width_buckets"],
        extra_manifests=extra_train_manifests,
    )
    val_ds = MeeteiLineDataset(
        val_manifest,
        vocab=vocab,
        target_height=nano_cfg.img_height,
        width_buckets=m_cfg_raw["width_buckets"],
    )
    batch_size = int(p_cfg["batch_size"])
    train_sampler = BucketBatchSampler(train_ds.bucket_ids, batch_size=batch_size, shuffle=True, drop_last=False)
    val_sampler = BucketBatchSampler(val_ds.bucket_ids, batch_size=batch_size, shuffle=False, drop_last=False)
    num_workers = int(p_cfg.get("num_workers", 2))

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_mayek_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_mayek_batch,
    )

    student = MayekFormerNanoRep(nano_cfg, vocab).to(device)
    p_counts = student.count_parameters()
    print(
        f"[distill_nano] Student params (unfused): train={p_counts['total_train']/1e6:.2f}M | "
        f"deploy_unfused={p_counts['full_deploy']/1e6:.2f}M"
    )

    teacher: Optional[MayekFormer2D] = None
    if teacher_ckpt is not None and teacher_ckpt.exists():
        t_raw = yaml.safe_load(teacher_config_path.read_text(encoding="utf-8"))
        t_cfg = MayekFormerConfig.from_dict(t_raw, preset=teacher_preset)
        teacher = MayekFormer2D(t_cfg, vocab).to(device)
        t_state = torch.load(teacher_ckpt, map_location=device, weights_only=False)
        t_state = t_state.get("model_state", t_state)
        missing, unexpected = teacher.load_state_dict(t_state, strict=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(
            f"[distill_nano] Loaded frozen Teacher {teacher_ckpt.name} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    else:
        print("[distill_nano] WARNING: No teacher checkpoint provided; training student with GT CTC + 3-Slot only.")

    criterion = MayekDistillationLoss(
        w_ctc_main=float(d_cfg["w_ctc_main"]),
        w_ctc_early=float(d_cfg["w_ctc_early"]),
        w_kd_main=float(d_cfg["w_kd_main"]),
        w_kd_early=float(d_cfg["w_kd_early"]),
        w_feat_align=float(d_cfg["w_feat_align"]),
        w_slots=float(d_cfg["w_slots"]),
        w_grl=float(d_cfg["w_grl"]),
        kd_temperature=float(d_cfg["kd_temperature"]),
    ).to(device)

    epochs = int(epochs_override or p_cfg["epochs"])
    base_lr = float(lr_override or p_cfg["lr"])
    min_lr = float(p_cfg["min_lr"])
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=base_lr,
        weight_decay=float(p_cfg["weight_decay"]),
        betas=(0.9, 0.98),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(total_steps * float(p_cfg["warmup_ratio"]))
    grl_max_lambda = float(d_cfg.get("grl_max_lambda", 0.15))

    start_epoch = 0
    global_step = 0
    best_acc = 0.0
    out_dir.mkdir(parents=True, exist_ok=True)

    if resume_ckpt is not None and resume_ckpt.exists():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_acc = float(ckpt.get("best_acc", 0.0))
        print(f"[distill_nano] Resumed {resume_ckpt} at epoch={start_epoch}, best_acc={best_acc:.4f}")
    elif init_from_ckpt is not None and init_from_ckpt.exists():
        ckpt = torch.load(init_from_ckpt, map_location=device, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        student.load_state_dict(state, strict=False)
        print(f"[distill_nano] Warm-started weights from {init_from_ckpt}")

    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    hist_file = out_dir / "history.json"
    history = []
    if resume_ckpt is not None and resume_ckpt.exists() and hist_file.exists():
        try:
            history = json.loads(hist_file.read_text(encoding="utf-8"))
        except Exception:
            history = []

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        student.train()
        train_sampler.set_epoch(epoch)
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            if global_step < warmup_steps:
                lr = base_lr * (global_step + 1) / max(warmup_steps, 1)
            else:
                prog = (global_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            p_prog = global_step / max(total_steps, 1)
            grl_lambda = grl_max_lambda * (2.0 / (1.0 + math.exp(-10.0 * p_prog)) - 1.0)

            images = batch["images"].to(device, non_blocking=True)
            dev_batch = {
                "ctc_targets": batch["ctc_targets"].to(device, non_blocking=True),
                "ctc_lengths": batch["ctc_lengths"].to(device, non_blocking=True),
                "base_targets": batch["base_targets"].to(device, non_blocking=True),
                "base_lengths": batch["base_lengths"].to(device, non_blocking=True),
                "cheitap_targets": batch["cheitap_targets"].to(device, non_blocking=True),
                "cheitap_lengths": batch["cheitap_lengths"].to(device, non_blocking=True),
                "mod_targets": batch["mod_targets"].to(device, non_blocking=True),
                "mod_lengths": batch["mod_lengths"].to(device, non_blocking=True),
                "domain_ids": batch["domain_ids"].to(device, non_blocking=True),
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_logits, t_hseq = (
                    teacher_forward_fast(teacher, images) if teacher is not None else (None, None)
                )
                s_out = student(images, grl_lambda=grl_lambda, return_aux=True)
                loss, _ = criterion(s_out, dev_batch, teacher_logits=t_logits, teacher_h_seq=t_hseq)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), float(p_cfg["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), float(p_cfg["grad_clip"]))
                optimizer.step()

            running_loss += float(loss.detach().item())
            n_batches += 1
            global_step += 1

        avg_loss = running_loss / max(n_batches, 1)
        val_metrics = evaluate_nano(student, val_loader, device, use_amp, amp_dtype)
        cur_acc = val_metrics["ctc_char_acc"]
        elapsed = time.time() - t0

        row = {"epoch": epoch + 1, "train_loss": avg_loss, "sec": round(elapsed, 1), **val_metrics}
        history.append(row)
        print(
            f"[Epoch {epoch+1:02d}/{epochs}] loss={avg_loss:.4f} | "
            f"Main CTC={val_metrics['ctc_char_acc']*100:.2f}% (DiacER={val_metrics['ctc_diacritic_er']*100:.2f}%) | "
            f"EarlyExit={val_metrics['early_exit_char_acc']*100:.2f}% (exit={val_metrics['early_exit_rate']*100:.1f}%) | "
            f"StageA={val_metrics['stage_a_char_acc']*100:.2f}% | {elapsed:.1f}s"
        )

        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_acc": max(best_acc, cur_acc),
            "model_config": nano_cfg.__dict__,
            "preset": preset,
            "model_state": student.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, last_path)
        if cur_acc >= best_acc:
            best_acc = cur_acc
            torch.save(ckpt_payload, best_path)
            print(f"  -> New best Nano checkpoint saved ({best_acc*100:.2f}%): {best_path}")

        hist_file.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill MayekFormer-2D v2.2 Teacher -> MayekFormer-Nano-Rep Student.")
    parser.add_argument("--config", type=Path, default=Path("configs/mayekformer_nano.yaml"))
    parser.add_argument("--preset", type=str, default="nano_rep_192", choices=["nano_rep_192", "nano_rep_256"])
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--teacher-ckpt", type=Path, default=None)
    parser.add_argument("--teacher-config", type=Path, default=Path("configs/mayekformer_2d.yaml"))
    parser.add_argument("--teacher-preset", type=str, default="phase1_v21")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--extra-train-manifests", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    train_distill(
        nano_config_path=args.config,
        preset=args.preset,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        out_dir=args.out_dir,
        teacher_ckpt=args.teacher_ckpt,
        teacher_config_path=args.teacher_config,
        teacher_preset=args.teacher_preset,
        resume_ckpt=args.resume,
        init_from_ckpt=args.init_from,
        epochs_override=args.epochs,
        lr_override=args.lr,
        extra_train_manifests=args.extra_train_manifests,
    )


if __name__ == "__main__":
    main()
