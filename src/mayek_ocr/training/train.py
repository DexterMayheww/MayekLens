"""MayekFormer-2D v2 Colab Pro Trainer (Auto-BF16 on L4/A100/G4, Auto-FP16 + GradScaler on T4).

Features:
- Multi-Size Aspect-Preserving (MSR) bucketed batching
- Automatic AMP precision detection (`bf16` vs `fp16` + `GradScaler`)
- Cosine LR schedule with linear warmup
- Zero-Init TPS warmup ramp (`alpha: 0 -> 1`) + GRL lambda ramp (`0 -> max_lambda`)
- Automatic Google Drive checkpointing (`best.pt` & `last.pt`) with seamless `--resume`
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
import yaml

from mayek_ocr.data.dataset import BucketBatchSampler, MeeteiLineDataset, collate_mayek_batch
from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.training.decode import compute_ocr_metrics
from mayek_ocr.training.losses import MayekMultiTaskLoss
from mayek_ocr.unicode_grammar import MeeteiMayekVocab


def detect_amp_settings(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return (use_amp, amp_dtype, use_scaler) tailored to L4/A100 (native BF16) vs T4 (FP16)."""
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def evaluate_model(
    model: MayekFormer2D,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    run_ultra: bool = True,
) -> Dict[str, float]:
    model.eval()
    ctc_preds, ultra_preds, targets = [], [], []
    for batch in val_loader:
        images = batch["images"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            p_ctc, _, _ = model.predict_fast_ctc(images)
            ctc_preds.extend(p_ctc)
            if run_ultra:
                p_ultra, _ = model.predict_ultra_refine(images)
                ultra_preds.extend(p_ultra)
        targets.extend(batch["texts"])

    m_ctc = compute_ocr_metrics(ctc_preds, targets)
    res = {f"ctc_{k}": v for k, v in m_ctc.items()}
    if run_ultra and ultra_preds:
        m_u = compute_ocr_metrics(ultra_preds, targets)
        res.update({f"ultra_{k}": v for k, v in m_u.items()})
    return res


def train(
    config_path: Path,
    preset: str,
    train_manifest: Path,
    val_manifest: Path,
    out_dir: Path,
    resume_ckpt: Optional[Path] = None,
    epochs_override: Optional[int] = None,
) -> Path:
    cfg: Dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    p_cfg = cfg["presets"][preset]
    l_cfg = cfg["loss"]
    m_cfg_raw = cfg["model"]

    vocab = MeeteiMayekVocab()
    model_cfg = MayekFormerConfig.from_dict(cfg, preset=preset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = detect_amp_settings(device)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[train] Device={gpu_name} | AMP={use_amp} ({amp_dtype}) | GradScaler={use_scaler} | Preset={preset}")

    train_ds = MeeteiLineDataset(
        train_manifest,
        vocab=vocab,
        target_height=model_cfg.img_height,
        width_buckets=m_cfg_raw["width_buckets"],
    )
    val_ds = MeeteiLineDataset(
        val_manifest,
        vocab=vocab,
        target_height=model_cfg.img_height,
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

    model = MayekFormer2D(model_cfg, vocab).to(device)
    params = model.count_parameters()
    print(f"[train] MayekFormer-2D v2 params: total={params['total']/1e6:.2f}M | fast_ctc={params['fast_ctc']/1e6:.2f}M")

    criterion = MayekMultiTaskLoss(
        vocab=vocab,
        w_refine=float(l_cfg["w_refine"]),
        w_ctc=float(l_cfg["w_ctc"]),
        w_slots=float(l_cfg["w_slots"]),
        w_grl=float(l_cfg["w_grl"]),
        w_tps_reg=float(l_cfg["w_tps_reg"]),
        label_smoothing=float(l_cfg["label_smoothing"]),
        diacritic_weight=float(l_cfg["diacritic_weight"]),
        mask_prob_min=float(l_cfg["mask_prob_min"]),
        mask_prob_max=float(l_cfg["mask_prob_max"]),
    ).to(device)

    epochs = int(epochs_override or p_cfg["epochs"])
    base_lr = float(p_cfg["lr"])
    min_lr = float(p_cfg["min_lr"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(p_cfg["weight_decay"]),
        betas=(0.9, 0.98),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(total_steps * float(p_cfg["warmup_ratio"]))
    tps_warmup_steps = int(m_cfg_raw.get("tps_warmup_steps", 1000))
    grl_max_lambda = float(m_cfg_raw.get("grl_max_lambda", 0.2))

    start_epoch = 0
    global_step = 0
    best_acc = 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    if resume_ckpt is not None and resume_ckpt.exists():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_acc = float(ckpt.get("best_acc", 0.0))
        print(f"[train] Resumed from {resume_ckpt} at epoch={start_epoch}, best_acc={best_acc:.4f}")

    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    history = []

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        train_sampler.set_epoch(epoch)
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            # Cosine LR schedule with linear warmup
            if global_step < warmup_steps:
                lr = base_lr * (global_step + 1) / max(warmup_steps, 1)
            else:
                prog = (global_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # TPS identity warmup & GRL lambda schedules
            if model.tps is not None:
                tps_alpha = min(1.0, max(0.0, (global_step - tps_warmup_steps * 0.25) / max(tps_warmup_steps, 1)))
                model.tps.set_warmup_alpha(tps_alpha)
            p_prog = global_step / max(total_steps, 1)
            grl_lambda = grl_max_lambda * (2.0 / (1.0 + math.exp(-10.0 * p_prog)) - 1.0)

            images = batch["images"].to(device, non_blocking=True)
            seq_ids = batch["seq_ids"].to(device, non_blocking=True)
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

            refine_in, refine_tgt, refine_mode, refine_mask = criterion.make_refine_inputs(seq_ids, global_step)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(
                    images,
                    refine_input_ids=refine_in,
                    refine_mode=refine_mode,
                    grl_lambda=grl_lambda,
                    return_aux=True,
                )
                loss, _ = criterion(outputs, dev_batch, refine_tgt, refine_mask)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(p_cfg["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(p_cfg["grad_clip"]))
                optimizer.step()

            running_loss += float(loss.detach().item())
            n_batches += 1
            global_step += 1

        avg_loss = running_loss / max(n_batches, 1)
        val_metrics = evaluate_model(model, val_loader, device, use_amp, amp_dtype, run_ultra=True)
        elapsed = time.time() - t0
        cur_acc = max(val_metrics.get("ultra_char_acc", 0.0), val_metrics.get("ctc_char_acc", 0.0))

        row = {"epoch": epoch + 1, "train_loss": avg_loss, "sec": round(elapsed, 1), **val_metrics}
        history.append(row)
        print(
            f"[Epoch {epoch+1:02d}/{epochs}] loss={avg_loss:.4f} | "
            f"CTC Acc={val_metrics['ctc_char_acc']*100:.2f}% (DiacER={val_metrics['ctc_diacritic_er']*100:.2f}%) | "
            f"Ultra Acc={val_metrics.get('ultra_char_acc', 0)*100:.2f}% | {elapsed:.1f}s"
        )

        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_acc": max(best_acc, cur_acc),
            "model_config": model_cfg.__dict__,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, last_path)
        if cur_acc >= best_acc:
            best_acc = cur_acc
            torch.save(ckpt_payload, best_path)
            print(f"  -> New best checkpoint saved ({best_acc*100:.2f}% Char Acc): {best_path}")

        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MayekFormer-2D v2 on Colab Pro (L4/T4/A100).")
    parser.add_argument("--config", type=Path, default=Path("configs/mayekformer_2d.yaml"))
    parser.add_argument("--preset", type=str, default="week1_poc", choices=["week1_poc", "stage1_full"])
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    train(
        config_path=args.config,
        preset=args.preset,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        out_dir=args.out_dir,
        resume_ckpt=args.resume,
        epochs_override=args.epochs,
    )


if __name__ == "__main__":
    main()
