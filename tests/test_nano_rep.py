"""Unit tests for MayekFormer-Nano-Rep, Rep-fusion parity, distillation loss, strip packing, and Static INT8 export."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.models.mayekformer_nano import MayekFormerNanoRep, MayekNanoConfig
from mayek_ocr.strip_packing import pack_lines_into_strips, run_packed_inference
from mayek_ocr.training.distill_nano import MayekDistillationLoss, teacher_forward_fast
from mayek_ocr.unicode_grammar import MeeteiMayekVocab


def _tiny_nano() -> tuple[MayekFormerNanoRep, MeeteiMayekVocab]:
    vocab = MeeteiMayekVocab()
    cfg = MayekNanoConfig(
        d_model=64,
        stem_channels=(16, 32, 48, 64),
        stage_a_layers=2,
        stage_b_rep_layers=1,
        use_global_attn=True,
        attn_heads=4,
        ffn_mult=2.0,
        dropout=0.0,
        teacher_d_model=64,
    )
    return MayekFormerNanoRep(cfg, vocab), vocab


def test_nano_192_deploy_parameter_budget():
    vocab = MeeteiMayekVocab()
    model = MayekFormerNanoRep(MayekNanoConfig(), vocab)
    model.eval()
    model.fuse_for_deploy(strip_training_heads=True)
    counts = model.count_parameters()
    assert counts["full_deploy"] <= 2_400_000, f"Fused Nano-192 too large: {counts['full_deploy']}"
    assert counts["stage_a_deploy"] < counts["full_deploy"]


def test_rep_fusion_is_algebraically_exact():
    torch.manual_seed(0)
    model, _ = _tiny_nano()
    # Give BatchNorm running stats non-trivial values to thoroughly test BN folding
    model.train()
    for _ in range(3):
        _ = model(torch.randn(2, 3, 64, 256), return_aux=False)
    model.eval()

    unfused = copy.deepcopy(model).eval()
    fused = copy.deepcopy(model).eval().fuse_for_deploy(strip_training_heads=True)

    for w in (128, 256, 384, 768):
        x = torch.randn(2, 3, 64, w)
        with torch.no_grad():
            u_out = unfused(x, return_aux=False)
            f_out = fused(x, return_aux=False)
        assert torch.allclose(u_out["ctc_logits"], f_out["ctc_logits"], atol=1e-4, rtol=1e-4)
        assert torch.allclose(u_out["early_ctc_logits"], f_out["early_ctc_logits"], atol=1e-4, rtol=1e-4)

    assert fused.is_fused
    assert fused.grl_head is None
    assert fused.teacher_proj is None


def test_distillation_loss_and_early_exit_forward_backward():
    torch.manual_seed(1)
    student, vocab = _tiny_nano()
    teacher = MayekFormer2D(
        MayekFormerConfig(
            d_model=64,
            stem_channels=(16, 32, 48, 64),
            encoder_layers=1,
            encoder_heads=4,
            ffn_mult=2.0,
            dropout=0.0,
            use_tps=False,
            decoder_layers=1,
            decoder_heads=4,
        ),
        vocab,
    ).eval()

    crit = MayekDistillationLoss()
    x = torch.randn(2, 3, 64, 256)
    ids0 = vocab.encode("ꯃꯤꯇꯩ")
    ids1 = vocab.encode("ꯏꯝꯐꯥꯜ")
    b0, c0, m0 = vocab.encode_slots("ꯃꯤꯇꯩ")
    b1, c1, m1 = vocab.encode_slots("ꯏꯝꯐꯥꯜ")
    batch = {
        "ctc_targets": torch.tensor(ids0 + ids1, dtype=torch.long),
        "ctc_lengths": torch.tensor([len(ids0), len(ids1)], dtype=torch.long),
        "base_targets": torch.tensor([v for v in b0 if v > 0] + [v for v in b1 if v > 0], dtype=torch.long),
        "base_lengths": torch.tensor([sum(v > 0 for v in b0), sum(v > 0 for v in b1)], dtype=torch.long),
        "cheitap_targets": torch.tensor([v for v in c0 if v > 0] + [v for v in c1 if v > 0], dtype=torch.long),
        "cheitap_lengths": torch.tensor([sum(v > 0 for v in c0), sum(v > 0 for v in c1)], dtype=torch.long),
        "mod_targets": torch.tensor([v for v in m0 if v > 0] + [v for v in m1 if v > 0], dtype=torch.long),
        "mod_lengths": torch.tensor([sum(v > 0 for v in m0), sum(v > 0 for v in m1)], dtype=torch.long),
        "domain_ids": torch.tensor([0, 1], dtype=torch.long),
    }

    t_logits, t_hseq = teacher_forward_fast(teacher, x)
    s_out = student(x, grl_lambda=0.1, return_aux=True)
    loss, metrics = crit(s_out, batch, teacher_logits=t_logits, teacher_h_seq=t_hseq)
    assert torch.isfinite(loss)
    assert metrics["l_kd_main"] >= 0.0
    loss.backward()

    student.eval()
    texts, confs, exit_rate = student.predict_early_exit(x, min_conf_threshold=0.95)
    assert len(texts) == 2 and len(confs) == 2 and 0.0 <= exit_rate <= 1.0


def test_horizontal_strip_packing_preserves_order_and_reduces_calls():
    imgs = [Image.new("RGB", (w, 64), color=(240, 240, 240)) for w in (160, 280, 190, 310, 140, 220)]
    canvases = pack_lines_into_strips(imgs, target_height=64, canvas_width=1024, gutter_px=28)
    assert len(canvases) < len(imgs)

    seen = set()
    for cv in canvases:
        assert cv.tensor_chw.shape[0] == 3 and cv.tensor_chw.shape[1] == 64
        for slot in cv.slots:
            assert 0 <= slot.frame_start < slot.frame_end <= cv.canvas_width // 4
            seen.add(slot.orig_index)
    assert seen == set(range(len(imgs)))

    preds, stats = run_packed_inference(
        images=imgs,
        infer_fn=lambda arr: np.zeros((arr.shape[0], arr.shape[-1] // 4, 10), dtype=np.float32),
        decode_fn=lambda lg: f"len={lg.shape[0]}",
        canvas_width=1024,
        batch_strips=2,
    )
    assert len(preds) == len(imgs)
    assert stats["lines_per_call"] > 1.0


def test_nano_onnx_static_qdq_export_and_parity(tmp_path: Path):
    if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("onnx / onnxruntime not installed in this environment")

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_nano_onnx.py"
    spec = importlib.util.spec_from_file_location("export_nano_onnx", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_nano_onnx"] = mod
    spec.loader.exec_module(mod)

    torch.manual_seed(7)
    model, vocab = _tiny_nano()
    model.eval()
    artifacts, meta = mod.export_nano_models(model, vocab, tmp_path)
    assert meta["fusion_parity"]["main_max_abs_err"] < 1e-4
    assert artifacts["full_int8_static"].exists()
    assert artifacts["stage1_int8"].exists()
    assert artifacts["stage2_int8"].exists()
    assert meta["sizes_mib"]["full_int8_static"] < meta["sizes_mib"]["full_fp32"]
