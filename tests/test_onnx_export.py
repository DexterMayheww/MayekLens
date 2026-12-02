"""Unit tests verifying mobile ONNX export wrappers and opset-17 + INT8 parity."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.unicode_grammar import BOS_ID, EOS_ID, MASK_ID, PAD_ID, MeeteiMayekVocab

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "export_onnx_mobile.py"
_SPEC = importlib.util.spec_from_file_location("export_onnx_mobile", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
export_onnx_mobile = importlib.util.module_from_spec(_SPEC)
sys.modules["export_onnx_mobile"] = export_onnx_mobile
_SPEC.loader.exec_module(export_onnx_mobile)


def _tiny_model() -> tuple[MayekFormer2D, MeeteiMayekVocab]:
    vocab = MeeteiMayekVocab()
    cfg = MayekFormerConfig(
        in_channels=3,
        img_height=64,
        d_model=64,
        stem_channels=(16, 32, 48, 64),
        encoder_layers=2,
        encoder_heads=4,
        ffn_mult=2.0,
        dropout=0.0,
        use_tps=False,
        decoder_layers=1,
        decoder_heads=4,
    )
    model = MayekFormer2D(cfg, vocab).eval()
    return model, vocab


def test_onnx_wrappers_exact_pytorch_parity():
    torch.manual_seed(0)
    model, _ = _tiny_model()
    ctc_wrap = export_onnx_mobile.MayekFormerONNXFastCTC(model).eval()
    ref_wrap = export_onnx_mobile.MayekFormerONNXRefine(model).eval()

    for w in (128, 256, 384):
        x = torch.randn(2, 3, 64, w)
        with torch.no_grad():
            pt_out = model(x, return_aux=False)
            w_logits, w_grid = ctc_wrap(x)
        assert torch.allclose(pt_out["ctc_logits"], w_logits, atol=1e-4, rtol=1e-4)
        assert torch.allclose(pt_out["grid_2d"], w_grid, atol=1e-4, rtol=1e-4)

    ids = torch.tensor([[BOS_ID, 6, MASK_ID, 10, EOS_ID, PAD_ID], [BOS_ID, 7, 8, EOS_ID, PAD_ID, PAD_ID]])
    grid = torch.randn(2, 4, 32, model.config.d_model)
    with torch.no_grad():
        pt_ref = model.refine_decoder(ids, grid, mode="bidirectional")
        w_ref = ref_wrap(ids, grid)
    assert torch.allclose(pt_ref, w_ref, atol=1e-4, rtol=1e-4)


def test_onnx_export_and_int8_runtime_parity(tmp_path: Path):
    if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("onnx / onnxruntime not installed in this environment")

    torch.manual_seed(7)
    model, vocab = _tiny_model()
    artifacts = export_onnx_mobile.export_mayekformer_onnx(
        model=model,
        vocab=vocab,
        out_dir=tmp_path,
        with_refine=True,
        keep_fp32=True,
    )
    report = export_onnx_mobile.verify_onnx_parity(model, vocab, artifacts, widths=(128, 256, 512))
    for w_str, m in report["buckets"].items():
        assert m["fp32_max_err"] < 1e-3, f"FP32 drift at W={w_str}: {m}"
        assert m["fp32_argmax_match"] >= 0.999
        assert m["int8_cosine_sim"] > 0.98
    assert report["refine"]["fp32_max_err"] < 1e-3
    assert report["refine"]["int8_cosine_sim"] > 0.98
    assert (tmp_path / "vocab_mtei.json").exists()
