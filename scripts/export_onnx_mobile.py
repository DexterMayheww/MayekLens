"""Export MayekFormer-2D v2/v2.1 to Mobile ONNX (opset 17 + Dynamic INT8) for Android (`onnxruntime-android`).

Produces strictly mobile-safe, dynamic-width ONNX graphs (no dynamic `Range` or `Einsum` ops,
precomputed RoPE slices up to W=1024 / L=192, standard MatMul/Softmax attention):
1. `mayekformer_ctc_int8.onnx`    (~16-18 MB): `images [B, 3, 64, W]` -> `(ctc_logits [B, W/4, V], grid_2d [B, 4, W/4, 384])`
2. `mayekformer_refine_int8.onnx` (~4-5 MB, optional `--with-refine`): `(token_ids [B, L], grid_2d [B, 4, W/4, 384])` -> `refine_logits [B, L, V]`
3. `vocab_mtei.json`: exact canonical token table & orthographic sets for Kotlin `MeeteiVocab.kt`.

Usage (on Colab):
    python scripts/export_onnx_mobile.py \
        --checkpoint /content/drive/MyDrive/MayekLens/checkpoints/phase1_v21/best.pt \
        --config configs/mayekformer_2d.yaml \
        --preset phase1_v21 \
        --out-dir /content/work/mobile_onnx \
        --with-refine \
        --val-manifest /content/work/synth_phase1/val/manifest.jsonl \
        --val-samples 200
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from mayek_ocr.models.backbone_2d import apply_rope, build_1d_rope
from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.unicode_grammar import (
    APUN_CHAR,
    BLANK_ID,
    BOS_ID,
    CHEIKHEI_CHAR,
    CHEISHING_MAYEK,
    CHEITAP_VOCALIC,
    EOS_ID,
    LONSUM_MAYEK,
    LUM_CHAR,
    MAPI_MAYEK,
    MASK_ID,
    NATIVE_56_SET,
    NUNG_CHAR,
    PAD_ID,
    MeeteiMayekVocab,
)


def _sdpa_onnx(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    head_dim: int,
    additive_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Explicit MatMul + Scale + Softmax + MatMul attention (100% opset-17 + INT8 portable)."""
    scale = 1.0 / math.sqrt(float(head_dim))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if additive_mask is not None:
        scores = scores + additive_mask
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


class MayekFormerONNXFastCTC(nn.Module):
    """ONNX-safe wrapper around MayekFormer2D's encoder + TriBand + Fast-CTC head.

    Reuses the exact trained parameters with zero weight changes while replacing:
    - dynamic `torch.arange` RoPE construction -> precomputed buffer slice `[:h, :w]`
    - `F.scaled_dot_product_attention` -> explicit MatMul/Softmax
    - `torch.einsum` in SoftBandVerticalRouter -> explicit MatMul (quantized by INT8)
    """

    def __init__(self, model: MayekFormer2D, max_h: int = 8, max_w: int = 256) -> None:
        super().__init__()
        if model.tps is not None:
            raise ValueError("Mobile ONNX wrapper expects use_tps=False (phase1_v21 / week1_poc).")
        self.encoder = model.encoder
        self.triband = model.triband
        self.ctc_main = model.ctc_head.main_ctc
        self.head_dim = model.encoder.head_dim

        y_dim = max(2, (self.head_dim // 4 // 2) * 2)
        x_dim = self.head_dim - y_dim
        cos_y, sin_y = build_1d_rope(max_h, y_dim, device=torch.device("cpu"), base=100.0)
        cos_x, sin_x = build_1d_rope(max_w, x_dim, device=torch.device("cpu"), base=10000.0)
        self.register_buffer("cos_y_tbl", cos_y, persistent=False)
        self.register_buffer("sin_y_tbl", sin_y, persistent=False)
        self.register_buffer("cos_x_tbl", cos_x, persistent=False)
        self.register_buffer("sin_x_tbl", sin_x, persistent=False)
        self.y_dim = y_dim
        self.x_dim = x_dim

    def _slice_2d_rope(self, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cy = self.cos_y_tbl[:h].unsqueeze(1).expand(h, w, self.y_dim).reshape(h * w, self.y_dim)
        sy = self.sin_y_tbl[:h].unsqueeze(1).expand(h, w, self.y_dim).reshape(h * w, self.y_dim)
        cx = self.cos_x_tbl[:w].unsqueeze(0).expand(h, w, self.x_dim).reshape(h * w, self.x_dim)
        sx = self.sin_x_tbl[:w].unsqueeze(0).expand(h, w, self.x_dim).reshape(h * w, self.x_dim)
        return torch.cat([cy, cx], dim=-1), torch.cat([sy, sx], dim=-1)

    def _run_block(
        self,
        blk: nn.Module,
        x_2d: torch.Tensor,
        cos_2d: torch.Tensor,
        sin_2d: torch.Tensor,
    ) -> torch.Tensor:
        x_2d = blk.axial_conv(x_2d)
        b, c, h, w = x_2d.shape
        x = x_2d.flatten(2).transpose(1, 2)  # [B, H'*W', C]

        h_norm = blk.norm1(x)
        qkv = blk.qkv(h_norm).reshape(b, h * w, 3, blk.num_heads, blk.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos_2d, sin_2d)
        k = apply_rope(k.transpose(1, 2), cos_2d, sin_2d)
        v = v.transpose(1, 2)

        attn_out = _sdpa_onnx(q, k, v, head_dim=blk.head_dim)
        attn_out = attn_out.transpose(1, 2).reshape(b, h * w, c)
        x = x + blk.proj(attn_out)
        x = x + blk.ffn(blk.norm2(x))
        return x.transpose(1, 2).reshape(b, c, h, w)

    def _run_triband(self, grid_2d: torch.Tensor) -> torch.Tensor:
        router = self.triband.router
        h = grid_2d.shape[1]
        x = grid_2d + router.row_pos[:, :h, :, :]
        k = router.key_proj(x)  # [B, H', W', C]
        v = router.val_proj(x)  # [B, H', W', C]

        # Replace einsum("mc,bhwc->bwmh") with standard matmul:
        # k_t: [B, W', H', C], queries_t: [C, 3] -> [B, W', H', 3] -> transpose -> [B, W', 3, H']
        k_t = k.permute(0, 2, 1, 3)
        scores = torch.matmul(k_t, router.band_queries.transpose(0, 1)).transpose(-2, -1) * router.scale
        attn = F.softmax(scores, dim=-1)  # [B, W', 3, H']
        v_t = v.permute(0, 2, 1, 3)       # [B, W', H', C]
        bands = torch.matmul(attn, v_t).permute(0, 2, 1, 3)  # [B, 3, W', C]

        bands = bands + self.triband.band_embed
        top_b = bands[:, 0]
        core_b = bands[:, 1]
        bot_b = bands[:, 2]

        top_local = self.triband.top_ctx(top_b.transpose(1, 2)).transpose(1, 2)
        bot_local = self.triband.bot_ctx(bot_b.transpose(1, 2)).transpose(1, 2)
        core_local = self.triband.core_ctx(core_b.transpose(1, 2)).transpose(1, 2)

        g_top = torch.sigmoid(self.triband.gate_top_to_core(torch.cat([core_local, top_local], dim=-1)))
        g_bot = torch.sigmoid(self.triband.gate_bot_to_core(torch.cat([core_local, bot_local], dim=-1)))
        core_enriched = core_b + g_top * top_local + g_bot * bot_local

        fused = self.triband.fuse_proj(torch.cat([top_local, core_enriched, bot_local], dim=-1))
        return self.triband.out_norm(core_enriched + fused)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder.stem(images)  # [B, C, 4, W//4]
        h = feat.shape[2]
        w = feat.shape[3]
        cos_2d, sin_2d = self._slice_2d_rope(h, w)

        for blk in self.encoder.blocks:
            feat = self._run_block(blk, feat, cos_2d, sin_2d)

        grid_2d = self.encoder.final_norm(feat.permute(0, 2, 3, 1).contiguous())
        h_seq = self._run_triband(grid_2d)
        ctc_logits = self.ctc_main(h_seq)
        return ctc_logits, grid_2d


class MayekFormerONNXRefine(nn.Module):
    """ONNX-safe bidirectional OrthoRefine-2D decoder taking `(token_ids, grid_2d)` -> `refine_logits`."""

    def __init__(self, model: MayekFormer2D, max_len: int = 192) -> None:
        super().__init__()
        self.decoder = model.refine_decoder
        self.d_model = model.refine_decoder.d_model
        self.head_dim = model.refine_decoder.head_dim
        cos_1d, sin_1d = build_1d_rope(max_len, self.head_dim, device=torch.device("cpu"))
        self.register_buffer("cos_1d_tbl", cos_1d, persistent=False)
        self.register_buffer("sin_1d_tbl", sin_1d, persistent=False)
        self.register_buffer("eye_tbl", torch.eye(max_len, dtype=torch.bool), persistent=False)

    def forward(self, token_ids: torch.Tensor, grid_2d: torch.Tensor) -> torch.Tensor:
        b, l = token_ids.shape
        memory = grid_2d.reshape(b, -1, self.d_model)
        cos_1d = self.cos_1d_tbl[:l]
        sin_1d = self.sin_1d_tbl[:l]

        # Additive bidirectional mask [B, 1, L, L]: 0.0 for valid keys or diagonal, -1e9 for PAD keys
        # Slice precomputed diagonal buffer instead of torch.eye() so ONNX emits zero EyeLike(bool) ops.
        key_valid = token_ids.ne(PAD_ID).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        eye = self.eye_tbl[:l, :l].unsqueeze(0).unsqueeze(0)
        allowed = key_valid | eye
        additive_mask = torch.where(
            allowed,
            torch.zeros(1, dtype=grid_2d.dtype, device=grid_2d.device),
            torch.full((1,), -1e9, dtype=grid_2d.dtype, device=grid_2d.device),
        )

        x = self.decoder.token_embed(token_ids)
        m = memory.shape[1]
        for layer in self.decoder.layers:
            h = layer.norm1(x)
            qkv = layer.self_qkv(h).reshape(b, l, 3, layer.num_heads, layer.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = apply_rope(q.transpose(1, 2), cos_1d, sin_1d)
            k = apply_rope(k.transpose(1, 2), cos_1d, sin_1d)
            v = v.transpose(1, 2)
            sa = _sdpa_onnx(q, k, v, head_dim=layer.head_dim, additive_mask=additive_mask)
            x = x + layer.self_proj(sa.transpose(1, 2).reshape(b, l, self.d_model))

            h2 = layer.norm2(x)
            cq = layer.cross_q(h2).reshape(b, l, layer.num_heads, layer.head_dim).transpose(1, 2)
            ckv = layer.cross_kv(memory).reshape(b, m, 2, layer.num_heads, layer.head_dim)
            ck, cv = ckv.unbind(dim=2)
            ca = _sdpa_onnx(cq, ck.transpose(1, 2), cv.transpose(1, 2), head_dim=layer.head_dim)
            x = x + layer.cross_proj(ca.transpose(1, 2).reshape(b, l, self.d_model))

            x = x + layer.ffn(layer.norm3(x))

        return self.decoder.lm_head(self.decoder.final_norm(x))


def export_vocab_json(vocab: MeeteiMayekVocab, out_path: Path) -> None:
    payload = {
        "vocab_size": vocab.vocab_size,
        "blank_id": BLANK_ID,
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "mask_id": MASK_ID,
        "id_to_token": list(vocab.id_to_token),
        "native_56": sorted(NATIVE_56_SET),
        "mapi_mayek": [c for c, _ in MAPI_MAYEK],
        "lonsum_mayek": [c for c, _ in LONSUM_MAYEK],
        "cheitap_vocalic": [c for c, _ in CHEITAP_VOCALIC],
        "cheishing_digits": [c for c, _ in CHEISHING_MAYEK],
        "nung": NUNG_CHAR,
        "lum": LUM_CHAR,
        "apun": APUN_CHAR,
        "cheikhei": CHEIKHEI_CHAR,
        "width_buckets": [128, 256, 384, 512, 768],
        "img_height": 64,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _quantize_dynamic_int8(fp32_path: Path, int8_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # Quantize MatMul + Gemm (Transformer attention, SwiGLU FFN, TriBand projections) to QUInt8.
    # Leaving the small 2D Conv stem in FP32 preserves sub-pixel diacritic edges with ~3.2-3.5x compression.
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    return int8_path


def _ctc_greedy_decode(logits: np.ndarray, vocab: MeeteiMayekVocab) -> Tuple[List[str], List[List[int]]]:
    argmax_ids = logits.argmax(axis=-1)
    texts: List[str] = []
    seqs: List[List[int]] = []
    for b in range(argmax_ids.shape[0]):
        seq: List[int] = []
        prev = -1
        for tid in argmax_ids[b].tolist():
            if tid != prev and tid not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
                seq.append(tid)
            prev = tid
        texts.append(vocab.repair_orthotactics(vocab.decode(seq)))
        seqs.append(seq)
    return texts, seqs


def export_mayekformer_onnx(
    model: MayekFormer2D,
    vocab: MeeteiMayekVocab,
    out_dir: Path,
    with_refine: bool = True,
    opset: int = 17,
    keep_fp32: bool = False,
) -> Dict[str, Path]:
    """Export MayekFormer2D to FP32 + Dynamic INT8 ONNX models and vocab_mtei.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()

    ctc_wrapper = MayekFormerONNXFastCTC(model).eval()
    ctc_fp32 = out_dir / "mayekformer_ctc_fp32.onnx"
    ctc_int8 = out_dir / "mayekformer_ctc_int8.onnx"

    dummy_img = torch.randn(1, 3, 64, 384, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            ctc_wrapper,
            (dummy_img,),
            str(ctc_fp32),
            opset_version=opset,
            input_names=["images"],
            output_names=["ctc_logits", "grid_2d"],
            dynamic_axes={
                "images": {0: "batch", 3: "width"},
                "ctc_logits": {0: "batch", 1: "w_prime"},
                "grid_2d": {0: "batch", 2: "w_prime"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
    _quantize_dynamic_int8(ctc_fp32, ctc_int8)

    artifacts: Dict[str, Path] = {
        "ctc_fp32": ctc_fp32,
        "ctc_int8": ctc_int8,
    }

    if with_refine:
        ref_wrapper = MayekFormerONNXRefine(model).eval()
        ref_fp32 = out_dir / "mayekformer_refine_fp32.onnx"
        ref_int8 = out_dir / "mayekformer_refine_int8.onnx"
        dummy_ids = torch.tensor([[BOS_ID, 6, MASK_ID, 8, EOS_ID, PAD_ID]], dtype=torch.long)
        dummy_grid = torch.randn(1, 4, 96, model.config.d_model, dtype=torch.float32)
        with torch.no_grad():
            torch.onnx.export(
                ref_wrapper,
                (dummy_ids, dummy_grid),
                str(ref_fp32),
                opset_version=opset,
                input_names=["token_ids", "grid_2d"],
                output_names=["refine_logits"],
                dynamic_axes={
                    "token_ids": {0: "batch", 1: "seq_len"},
                    "grid_2d": {0: "batch", 2: "w_prime"},
                    "refine_logits": {0: "batch", 1: "seq_len"},
                },
                do_constant_folding=True,
                dynamo=False,
            )
        _quantize_dynamic_int8(ref_fp32, ref_int8)
        artifacts["refine_fp32"] = ref_fp32
        artifacts["refine_int8"] = ref_int8

    vocab_json = out_dir / "vocab_mtei.json"
    export_vocab_json(vocab, vocab_json)
    artifacts["vocab_json"] = vocab_json

    if not keep_fp32:
        # Caller can inspect FP32 parity before deleting, or pass keep_fp32=True.
        pass
    return artifacts


def verify_onnx_parity(
    model: MayekFormer2D,
    vocab: MeeteiMayekVocab,
    artifacts: Dict[str, Path],
    widths: Sequence[int] = (128, 256, 384, 512, 768),
) -> Dict[str, Any]:
    """Verify exact numerical & token parity across all dynamic width buckets."""
    import onnxruntime as ort

    model = model.eval().cpu()
    sess_fp32 = ort.InferenceSession(str(artifacts["ctc_fp32"]), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(artifacts["ctc_int8"]), providers=["CPUExecutionProvider"])

    report: Dict[str, Any] = {"buckets": {}}
    torch.manual_seed(42)

    for w in widths:
        x = torch.randn(1, 3, 64, w, dtype=torch.float32)
        with torch.no_grad():
            out_pt = model(x, return_aux=False)
            pt_logits = out_pt["ctc_logits"].numpy()
            pt_grid = out_pt["grid_2d"].numpy()

        t0 = time.perf_counter()
        fp32_logits, fp32_grid = sess_fp32.run(None, {"images": x.numpy()})
        ms_fp32 = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        int8_logits, int8_grid = sess_int8.run(None, {"images": x.numpy()})
        ms_int8 = (time.perf_counter() - t1) * 1000.0

        fp32_max_err = float(np.max(np.abs(pt_logits - fp32_logits)))
        grid_max_err = float(np.max(np.abs(pt_grid - fp32_grid)))
        int8_cos = float(
            np.dot(pt_logits.ravel(), int8_logits.ravel())
            / (np.linalg.norm(pt_logits.ravel()) * np.linalg.norm(int8_logits.ravel()) + 1e-8)
        )
        fp32_tok_match = float(np.mean(pt_logits.argmax(-1) == fp32_logits.argmax(-1)))
        int8_tok_match = float(np.mean(pt_logits.argmax(-1) == int8_logits.argmax(-1)))

        report["buckets"][str(w)] = {
            "fp32_max_err": fp32_max_err,
            "fp32_grid_max_err": grid_max_err,
            "fp32_argmax_match": fp32_tok_match,
            "int8_cosine_sim": int8_cos,
            "int8_argmax_match": int8_tok_match,
            "cpu_ms_fp32": round(ms_fp32, 1),
            "cpu_ms_int8": round(ms_int8, 1),
        }

    if "refine_fp32" in artifacts and "refine_int8" in artifacts:
        ref_fp32 = ort.InferenceSession(str(artifacts["refine_fp32"]), providers=["CPUExecutionProvider"])
        ref_int8 = ort.InferenceSession(str(artifacts["refine_int8"]), providers=["CPUExecutionProvider"])
        ids = torch.tensor([[BOS_ID, 6, MASK_ID, 9, 12, EOS_ID, PAD_ID]], dtype=torch.long)
        grid = torch.randn(1, 4, 64, model.config.d_model, dtype=torch.float32)
        with torch.no_grad():
            pt_ref = model.refine_decoder(ids, grid, mode="bidirectional").numpy()
        o_fp32 = ref_fp32.run(None, {"token_ids": ids.numpy(), "grid_2d": grid.numpy()})[0]
        o_int8 = ref_int8.run(None, {"token_ids": ids.numpy(), "grid_2d": grid.numpy()})[0]
        report["refine"] = {
            "fp32_max_err": float(np.max(np.abs(pt_ref - o_fp32))),
            "int8_cosine_sim": float(
                np.dot(pt_ref.ravel(), o_int8.ravel())
                / (np.linalg.norm(pt_ref.ravel()) * np.linalg.norm(o_int8.ravel()) + 1e-8)
            ),
            "int8_argmax_match": float(np.mean(pt_ref.argmax(-1) == o_int8.argmax(-1))),
        }

    report["sizes_mb"] = {
        k: round(p.stat().st_size / (1024 * 1024), 2)
        for k, p in artifacts.items()
        if p.exists()
    }
    return report


def evaluate_manifest_parity(
    model: MayekFormer2D,
    vocab: MeeteiMayekVocab,
    onnx_int8_path: Path,
    manifest_path: Path,
    max_samples: int = 200,
) -> Dict[str, float]:
    """Compare PyTorch FP32 vs ONNX INT8 Character Accuracy / CER on real validation images."""
    import onnxruntime as ort
    from mayek_ocr.data.dataset import MeeteiLineDataset
    from mayek_ocr.training.decode import compute_ocr_metrics

    ds = MeeteiLineDataset(manifest_path, vocab=vocab, target_height=64)
    n = min(len(ds), max_samples)
    sess = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])
    model = model.eval().cpu()

    pt_preds: List[str] = []
    ort_preds: List[str] = []
    targets: List[str] = []
    latencies: List[float] = []

    for i in range(n):
        sample = ds[i]
        img = sample["image"].unsqueeze(0)  # [1, 3, 64, W_bucket]
        with torch.no_grad():
            p_pt, _, _ = model.predict_fast_ctc(img)
        t0 = time.perf_counter()
        logits, _ = sess.run(None, {"images": img.numpy()})
        latencies.append((time.perf_counter() - t0) * 1000.0)
        p_ort, _ = _ctc_greedy_decode(logits, vocab)

        pt_preds.append(p_pt[0])
        ort_preds.append(p_ort[0])
        targets.append(sample["text"])

    m_pt = compute_ocr_metrics(pt_preds, targets)
    m_ort = compute_ocr_metrics(ort_preds, targets)
    return {
        "n_samples": float(n),
        "pt_cer": m_pt["cer"],
        "pt_char_acc": m_pt["char_acc"],
        "onnx_int8_cer": m_ort["cer"],
        "onnx_int8_char_acc": m_ort["char_acc"],
        "cer_delta": abs(m_ort["cer"] - m_pt["cer"]),
        "exact_str_agreement": float(np.mean([a == b for a, b in zip(pt_preds, ort_preds)])),
        "median_cpu_ms": float(np.median(latencies)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MayekFormer-2D to mobile ONNX opset 17 + INT8.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/mayekformer_2d.yaml"))
    parser.add_argument("--preset", type=str, default="phase1_v21")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--with-refine", action="store_true", help="Also export OrthoRefine-2D INT8 decoder")
    parser.add_argument("--keep-fp32", action="store_true", help="Keep FP32 .onnx files after parity check")
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--val-samples", type=int, default=200)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    vocab = MeeteiMayekVocab()
    model_cfg = MayekFormerConfig.from_dict(cfg, preset=args.preset)
    model = MayekFormer2D(model_cfg, vocab)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[export_onnx] Loaded {args.checkpoint} (missing={len(missing)}, unexpected={len(unexpected)})")

    artifacts = export_mayekformer_onnx(
        model=model,
        vocab=vocab,
        out_dir=args.out_dir,
        with_refine=args.with_refine,
        keep_fp32=args.keep_fp32,
    )
    parity = verify_onnx_parity(model, vocab, artifacts)
    print("[export_onnx] Dynamic-Bucket Parity Report:")
    print(json.dumps(parity, indent=2))

    if args.val_manifest is not None and args.val_manifest.exists():
        val_rep = evaluate_manifest_parity(
            model=model,
            vocab=vocab,
            onnx_int8_path=artifacts["ctc_int8"],
            manifest_path=args.val_manifest,
            max_samples=args.val_samples,
        )
        parity["val_parity"] = val_rep
        print("[export_onnx] Validation Manifest Parity:")
        print(json.dumps(val_rep, indent=2))

    (args.out_dir / "onnx_parity_report.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    if not args.keep_fp32:
        for k in ("ctc_fp32", "refine_fp32"):
            if k in artifacts and artifacts[k].exists():
                artifacts[k].unlink()
                print(f"[export_onnx] Cleaned intermediate FP32 file: {artifacts[k].name}")


if __name__ == "__main__":
    main()
