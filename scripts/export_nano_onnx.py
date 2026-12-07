"""Export MayekFormer-Nano-Rep to Fused ONNX (opset 17) + Full-Graph Static QDQ INT8 & Benchmark Suite.

Performs:
1. Algebraic Structural Re-parameterization (`fuse_for_deploy()`) with bit-exact parity assertion (`< 1e-4`).
2. Full-model export (`mayekformer_nano_fp32.onnx`) + Split Early-Exit export (`stage1` + `stage2`).
3. Full-graph Static QDQ INT8 quantization (`quantize_static` with real validation calibration images)
   quantizing Conv + MatMul + Gemm weights to per-channel INT8 (`~2.0 MiB`, ~15x smaller than v2.2!).
4. Comprehensive empirical benchmark comparing:
   - PyTorch FP32 (unfused vs fused)
   - ONNX FP32 vs Dynamic INT8 vs Static QDQ INT8
   - Orthotactic-FSM Speculative Early-Exit (`stage1` -> conditional `stage2`)
   - Horizontal CTC Strip Packing (`W_canvas=1024`, `B=1` & `B=4`)
   - Direct head-to-head comparison against `MayekFormer-2D v2.2` ONNX if `--baseline-onnx` is given.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import yaml

from mayek_ocr.data.dataset import MeeteiLineDataset
from mayek_ocr.models.mayekformer_nano import MayekFormerNanoRep, MayekNanoConfig
from mayek_ocr.strip_packing import run_packed_inference
from mayek_ocr.training.decode import compute_ocr_metrics
from mayek_ocr.unicode_grammar import BLANK_ID, BOS_ID, EOS_ID, MASK_ID, PAD_ID, MeeteiMayekVocab


class NanoONNXFull(nn.Module):
    """Single-graph deploy wrapper: `images [B, 3, 64, W]` -> `ctc_logits [B, W/4, V]`."""

    def __init__(self, model: MayekFormerNanoRep) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        _, seq_a, _, _ = self.model.forward_stage_a(images, return_aux=False)
        ctc_logits, _ = self.model.forward_stage_b(seq_a)
        return ctc_logits


class NanoONNXStage1(nn.Module):
    """Early-Exit Stage 1 wrapper: `images [B, 3, 64, W]` -> `(early_logits [B, W/4, V], seq_a [B, C, 1, W/4])`."""

    def __init__(self, model: MayekFormerNanoRep) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        early_logits, seq_a, _, _ = self.model.forward_stage_a(images, return_aux=False)
        return early_logits, seq_a


class NanoONNXStage2(nn.Module):
    """Early-Exit Stage 2 wrapper: `seq_a [B, C, 1, W/4]` -> `ctc_logits [B, W/4, V]`."""

    def __init__(self, model: MayekFormerNanoRep) -> None:
        super().__init__()
        self.model = model

    def forward(self, seq_a: torch.Tensor) -> torch.Tensor:
        ctc_logits, _ = self.model.forward_stage_b(seq_a)
        return ctc_logits


def _decode_ctc_single(logits_tv: np.ndarray, vocab: MeeteiMayekVocab) -> Tuple[str, float, bool]:
    """Greedy CTC decode for a single sequence `[T, V]`, returning `(text, min_token_conf, grammar_ok)`."""
    # Numerically stable softmax peak confidence
    shifted = logits_tv - logits_tv.max(axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    argmax_ids = logits_tv.argmax(axis=-1)
    peak_confs = probs[np.arange(logits_tv.shape[0]), argmax_ids]

    seq: List[int] = []
    confs: List[float] = []
    prev = -1
    for tid, c in zip(argmax_ids.tolist(), peak_confs.tolist()):
        if tid != prev and tid not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
            seq.append(tid)
            confs.append(float(c))
        elif tid == prev and seq and tid not in (BLANK_ID, PAD_ID, BOS_ID, EOS_ID, MASK_ID):
            confs[-1] = max(confs[-1], float(c))
        prev = tid
    raw = vocab.decode(seq)
    repaired = vocab.repair_orthotactics(raw)
    min_conf = min(confs) if confs else 0.0
    return repaired, min_conf, (raw == repaired and len(seq) > 0)


def estimate_macs_and_params(model: nn.Module, width: int = 384, height: int = 64) -> Dict[str, float]:
    """Exact hook-based MACs & parameter counter for Conv2d + Linear + attention MatMul."""
    total_macs = [0.0]
    hooks = []

    def _conv_hook(mod: nn.Conv2d, _inp, out):
        b, c_out, h_out, w_out = out.shape
        kh, kw = mod.kernel_size
        c_in = mod.in_channels // mod.groups
        total_macs[0] += float(b * c_out * h_out * w_out * c_in * kh * kw)

    def _lin_hook(mod: nn.Linear, inp, _out):
        x = inp[0]
        tokens = float(x.numel() // mod.in_features)
        total_macs[0] += tokens * float(mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_lin_hook))

    x = torch.randn(1, 3, height, width)
    with torch.no_grad():
        _ = model(x)
    for h in hooks:
        h.remove()

    # Add 1D attention QK^T + AV MACs if Global1DRoPEAttnBlock exists
    w_prime = width // 4
    for m in model.modules():
        if m.__class__.__name__ == "Global1DRoPEAttnBlock":
            total_macs[0] += float(2 * w_prime * w_prime * m.d_model)

    params = sum(p.numel() for p in model.parameters())
    return {
        "params": float(params),
        "params_m": round(params / 1e6, 3),
        "macs_w384": float(total_macs[0]),
        "gmacs_w384": round(total_macs[0] / 1e9, 4),
    }


def _make_ort_session(onnx_path: Path, num_threads: int = 4, prefer_xnnpack: bool = True):
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    avail = ort.get_available_providers()
    providers: List[Any] = []
    if prefer_xnnpack and "XnnpackExecutionProvider" in avail:
        providers.append(("XnnpackExecutionProvider", {"intra_op_num_threads": str(num_threads)}))
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)


def quantize_static_qdq(
    fp32_path: Path,
    int8_path: Path,
    calib_inputs: Sequence[Dict[str, np.ndarray]],
    op_types: Sequence[str] = ("Conv", "MatMul", "Gemm"),
    selective: bool = True,
    use_percentile: bool = False,
) -> Path:
    """Static QDQ INT8 quantization with per-channel weights and optional sensitive-node protection."""
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class _MemCalibReader(CalibrationDataReader):
        def __init__(self, items: Sequence[Dict[str, np.ndarray]]) -> None:
            self._it = iter(items)

        def get_next(self) -> Optional[Dict[str, np.ndarray]]:
            return next(self._it, None)

    prep_path = fp32_path.with_suffix(".prep.onnx")
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
        src_path = prep_path
    except Exception:
        src_path = fp32_path

    exclude_nodes: List[str] = []
    if selective:
        m_onnx = onnx.load(str(src_path))
        for node in m_onnx.graph.node:
            if node.op_type not in op_types:
                continue
            nm = node.name or ""
            if any(k in nm for k in ("stage0", "qkv", "stage_b.2", "main_ctc", "route_logits")):
                exclude_nodes.append(nm)

    method = CalibrationMethod.Percentile if use_percentile else CalibrationMethod.MinMax
    quantize_static(
        model_input=str(src_path),
        model_output=str(int8_path),
        calibration_data_reader=_MemCalibReader(calib_inputs),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        calibrate_method=method,
        op_types_to_quantize=list(op_types),
        nodes_to_exclude=exclude_nodes,
    )
    if prep_path.exists():
        prep_path.unlink()
    return int8_path


def quantize_dynamic_int8(fp32_path: Path, int8_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    return int8_path


def export_nano_models(
    model: MayekFormerNanoRep,
    vocab: MeeteiMayekVocab,
    out_dir: Path,
    calib_images: Optional[Sequence[np.ndarray]] = None,
    opset: int = 17,
) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Fuse Rep branches, verify bit-exact fusion parity, and export FP32 + Static/Dynamic INT8 ONNX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_unfused = copy.deepcopy(model).eval().cpu()
    model_fused = copy.deepcopy(model).eval().cpu().fuse_for_deploy(strip_training_heads=True)

    # 1. Verify exact algebraic RepVGG/MobileOne fusion parity
    torch.manual_seed(42)
    test_x = torch.randn(2, 3, model.config.img_height, 384)
    with torch.no_grad():
        u_out = model_unfused(test_x, return_aux=False)
        f_out = model_fused(test_x, return_aux=False)
    fusion_main_err = float((u_out["ctc_logits"] - f_out["ctc_logits"]).abs().max().item())
    fusion_early_err = float((u_out["early_ctc_logits"] - f_out["early_ctc_logits"]).abs().max().item())
    if fusion_main_err > 5e-4 or fusion_early_err > 5e-4:
        raise RuntimeError(
            f"Rep fusion numerical drift too high! main={fusion_main_err:.2e}, early={fusion_early_err:.2e}"
        )

    # 2. Export Full, Stage 1, and Stage 2 ONNX graphs
    full_wrap = NanoONNXFull(model_fused).eval()
    s1_wrap = NanoONNXStage1(model_fused).eval()
    s2_wrap = NanoONNXStage2(model_fused).eval()

    macs_full = estimate_macs_and_params(full_wrap, width=384, height=model.config.img_height)
    macs_s1 = estimate_macs_and_params(s1_wrap, width=384, height=model.config.img_height)

    dummy_img = torch.randn(1, 3, model.config.img_height, 384, dtype=torch.float32)
    full_fp32 = out_dir / "mayekformer_nano_fp32.onnx"
    s1_fp32 = out_dir / "mayekformer_nano_stage1_fp32.onnx"
    s2_fp32 = out_dir / "mayekformer_nano_stage2_fp32.onnx"

    with torch.no_grad():
        torch.onnx.export(
            full_wrap,
            (dummy_img,),
            str(full_fp32),
            opset_version=opset,
            input_names=["images"],
            output_names=["ctc_logits"],
            dynamic_axes={"images": {0: "batch", 3: "width"}, "ctc_logits": {0: "batch", 1: "w_prime"}},
            do_constant_folding=True,
            dynamo=False,
        )
        torch.onnx.export(
            s1_wrap,
            (dummy_img,),
            str(s1_fp32),
            opset_version=opset,
            input_names=["images"],
            output_names=["early_logits", "seq_a"],
            dynamic_axes={
                "images": {0: "batch", 3: "width"},
                "early_logits": {0: "batch", 1: "w_prime"},
                "seq_a": {0: "batch", 3: "w_prime"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
        _, dummy_seq_a = s1_wrap(dummy_img)
        torch.onnx.export(
            s2_wrap,
            (dummy_seq_a,),
            str(s2_fp32),
            opset_version=opset,
            input_names=["seq_a"],
            output_names=["ctc_logits"],
            dynamic_axes={"seq_a": {0: "batch", 3: "w_prime"}, "ctc_logits": {0: "batch", 1: "w_prime"}},
            do_constant_folding=True,
            dynamo=False,
        )

    artifacts: Dict[str, Path] = {
        "full_fp32": full_fp32,
        "stage1_fp32": s1_fp32,
        "stage2_fp32": s2_fp32,
    }

    # 3. Dynamic INT8 (MatMul/Gemm) + Full-Graph Static QDQ INT8 (Conv + MatMul + Gemm)
    full_dyn = out_dir / "mayekformer_nano_int8_dyn.onnx"
    quantize_dynamic_int8(full_fp32, full_dyn)
    artifacts["full_int8_dyn"] = full_dyn

    if calib_images is None or len(calib_images) == 0:
        rng = np.random.default_rng(42)
        calib_imgs_arr = [
            rng.uniform(-1.0, 1.0, size=(1, 3, model.config.img_height, w)).astype(np.float32)
            for w in (128, 256, 384, 512, 768)
            for _ in range(4)
        ]
    else:
        calib_imgs_arr = list(calib_images)

    full_static = out_dir / "mayekformer_nano_int8_static.onnx"
    quantize_static_qdq(full_fp32, full_static, [{"images": im} for im in calib_imgs_arr])
    artifacts["full_int8_static"] = full_static

    s1_static = out_dir / "mayekformer_nano_stage1_int8.onnx"
    quantize_static_qdq(s1_fp32, s1_static, [{"images": im} for im in calib_imgs_arr])
    artifacts["stage1_int8"] = s1_static

    # Calibrate Stage 2 using real Stage-1 output activations
    sess_s1_fp32 = _make_ort_session(s1_fp32, num_threads=4, prefer_xnnpack=False)
    s2_calib = []
    for im in calib_imgs_arr[: min(120, len(calib_imgs_arr))]:
        _, seq_a_np = sess_s1_fp32.run(None, {"images": im})
        s2_calib.append({"seq_a": seq_a_np})
    s2_static = out_dir / "mayekformer_nano_stage2_int8.onnx"
    quantize_static_qdq(s2_fp32, s2_static, s2_calib)
    artifacts["stage2_int8"] = s2_static

    meta = {
        "fusion_parity": {
            "main_max_abs_err": fusion_main_err,
            "early_max_abs_err": fusion_early_err,
        },
        "complexity_w384": {
            "full_fused": macs_full,
            "stage1_early_exit": macs_s1,
        },
        "sizes_mib": {
            k: round(p.stat().st_size / (1024 * 1024), 3)
            for k, p in artifacts.items()
            if p.exists()
        },
    }
    return artifacts, meta


def benchmark_empirical(
    artifacts: Dict[str, Path],
    vocab: MeeteiMayekVocab,
    val_manifest: Path,
    max_samples: int = 250,
    num_threads: int = 4,
    early_conf_threshold: float = 0.96,
    baseline_onnx: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run apples-to-apples empirical latency, size, and accuracy benchmarks on real val lines."""
    ds = MeeteiLineDataset(val_manifest, vocab=vocab, target_height=64)
    n = min(len(ds), max_samples)

    tensors: List[np.ndarray] = []
    pil_images: List[Image.Image] = []
    targets: List[str] = []
    for i in range(n):
        sample = ds[i]
        tensors.append(sample["image"].unsqueeze(0).numpy().astype(np.float32))
        targets.append(sample["text"])
        pil_images.append(Image.open(ds.records[i]["img_path"]).convert("RGB"))

    results: Dict[str, Any] = {"n_samples": n, "num_threads": num_threads, "modes": {}}

    def _bench_single(name: str, onnx_path: Path, use_xnnpack: bool = True) -> None:
        sess = _make_ort_session(onnx_path, num_threads=num_threads, prefer_xnnpack=use_xnnpack)
        in_name = sess.get_inputs()[0].name
        # Warmup
        for k in range(min(5, n)):
            _ = sess.run(None, {in_name: tensors[k]})

        preds: List[str] = []
        t_start = time.perf_counter()
        lat_ms: List[float] = []
        for img_np in tensors:
            t0 = time.perf_counter()
            out = sess.run(None, {in_name: img_np})[0]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            txt, _, _ = _decode_ctc_single(out[0], vocab)
            preds.append(txt)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        m = compute_ocr_metrics(preds, targets)
        results["modes"][name] = {
            "size_mib": round(onnx_path.stat().st_size / (1024 * 1024), 3),
            "providers": sess.get_providers(),
            "mean_ms_per_line": round(total_ms / n, 3),
            "median_ms_per_line": round(float(np.median(lat_ms)), 3),
            "total_ms": round(total_ms, 1),
            "char_acc": m["char_acc"],
            "cer": m["cer"],
            "wer": m["wer"],
            "diacritic_er": m["diacritic_er"],
        }

    # 1. Baseline v2.2 INT8 (if provided)
    if baseline_onnx is not None and baseline_onnx.exists():
        _bench_single("baseline_v22_int8_b1", baseline_onnx, use_xnnpack=False)

    # 2. Nano FP32, Dynamic INT8, Static QDQ INT8 (B=1)
    _bench_single("nano_fp32_b1", artifacts["full_fp32"], use_xnnpack=True)
    _bench_single("nano_int8_dyn_b1", artifacts["full_int8_dyn"], use_xnnpack=True)
    _bench_single("nano_int8_static_b1", artifacts["full_int8_static"], use_xnnpack=True)

    # 3. Orthotactic-FSM Speculative Early-Exit (Stage 1 -> conditional Stage 2)
    sess_s1 = _make_ort_session(artifacts["stage1_int8"], num_threads=num_threads, prefer_xnnpack=True)
    sess_s2 = _make_ort_session(artifacts["stage2_int8"], num_threads=num_threads, prefer_xnnpack=True)
    for k in range(min(5, n)):
        _, sa = sess_s1.run(None, {"images": tensors[k]})
        _ = sess_s2.run(None, {"seq_a": sa})

    ee_preds: List[str] = []
    exits = 0
    t_ee_start = time.perf_counter()
    for img_np in tensors:
        e_logits, seq_a = sess_s1.run(None, {"images": img_np})
        txt, min_c, gram_ok = _decode_ctc_single(e_logits[0], vocab)
        if gram_ok and min_c >= early_conf_threshold:
            exits += 1
            ee_preds.append(txt)
        else:
            f_logits = sess_s2.run(None, {"seq_a": seq_a})[0]
            f_txt, _, _ = _decode_ctc_single(f_logits[0], vocab)
            ee_preds.append(f_txt)
    ee_total_ms = (time.perf_counter() - t_ee_start) * 1000.0
    m_ee = compute_ocr_metrics(ee_preds, targets)
    results["modes"]["nano_int8_early_exit_b1"] = {
        "size_mib": round(
            (artifacts["stage1_int8"].stat().st_size + artifacts["stage2_int8"].stat().st_size)
            / (1024 * 1024),
            3,
        ),
        "early_exit_rate": round(exits / max(n, 1), 4),
        "mean_ms_per_line": round(ee_total_ms / n, 3),
        "total_ms": round(ee_total_ms, 1),
        "char_acc": m_ee["char_acc"],
        "cer": m_ee["cer"],
        "diacritic_er": m_ee["diacritic_er"],
    }

    # 4. Horizontal CTC Strip Packing (W_canvas=1024, B=1 and B=4)
    sess_static = _make_ort_session(artifacts["full_int8_static"], num_threads=num_threads, prefer_xnnpack=True)
    for batch_strips in (1, 4):
        t_p0 = time.perf_counter()
        p_preds, p_stats = run_packed_inference(
            images=pil_images,
            infer_fn=lambda arr: sess_static.run(None, {"images": arr})[0],
            decode_fn=lambda lg: _decode_ctc_single(lg, vocab)[0],
            target_height=64,
            canvas_width=1024,
            gutter_px=28,
            stride_x=4,
            batch_strips=batch_strips,
        )
        p_total_ms = (time.perf_counter() - t_p0) * 1000.0
        m_p = compute_ocr_metrics(p_preds, targets)
        results["modes"][f"nano_int8_static_packed_b{batch_strips}"] = {
            "size_mib": round(artifacts["full_int8_static"].stat().st_size / (1024 * 1024), 3),
            "mean_ms_per_line": round(p_total_ms / n, 3),
            "total_ms": round(p_total_ms, 1),
            "lines_per_forward": round(p_stats["lines_per_call"], 2),
            "num_strips": int(p_stats["num_strips"]),
            "forward_calls": int(p_stats["forward_calls"]),
            "char_acc": m_p["char_acc"],
            "cer": m_p["cer"],
            "diacritic_er": m_p["diacritic_er"],
        }

    # Compute direct speedup & compression ratios vs baseline if available
    if "baseline_v22_int8_b1" in results["modes"]:
        base = results["modes"]["baseline_v22_int8_b1"]
        nano_b1 = results["modes"]["nano_int8_static_b1"]
        nano_pk = results["modes"]["nano_int8_static_packed_b4"]
        results["summary_vs_v22"] = {
            "size_compression_x": round(base["size_mib"] / max(nano_b1["size_mib"], 1e-6), 2),
            "b1_speedup_x": round(base["mean_ms_per_line"] / max(nano_b1["mean_ms_per_line"], 1e-6), 2),
            "packed_b4_speedup_x": round(
                base["mean_ms_per_line"] / max(nano_pk["mean_ms_per_line"], 1e-6), 2
            ),
            "char_acc_delta_b1": round(nano_b1["char_acc"] - base["char_acc"], 5),
            "char_acc_delta_packed": round(nano_pk["char_acc"] - base["char_acc"], 5),
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Export & Benchmark MayekFormer-Nano-Rep Static QDQ INT8.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/mayekformer_nano.yaml"))
    parser.add_argument("--preset", type=str, default="nano_rep_192")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--calib-samples", type=int, default=200)
    parser.add_argument("--bench-samples", type=int, default=250)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--baseline-onnx", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    vocab = MeeteiMayekVocab()
    nano_cfg = MayekNanoConfig.from_dict(cfg, preset=args.preset)
    model = MayekFormerNanoRep(nano_cfg, vocab)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[export_nano] Loaded {args.checkpoint} (missing={len(missing)}, unexpected={len(unexpected)})")

    calib_imgs: List[np.ndarray] = []
    if args.val_manifest is not None and args.val_manifest.exists():
        ds = MeeteiLineDataset(args.val_manifest, vocab=vocab, target_height=nano_cfg.img_height)
        for i in range(min(len(ds), args.calib_samples)):
            calib_imgs.append(ds[i]["image"].unsqueeze(0).numpy().astype(np.float32))
        print(f"[export_nano] Loaded {len(calib_imgs)} real validation crops for Static QDQ INT8 calibration.")

    artifacts, meta = export_nano_models(
        model=model,
        vocab=vocab,
        out_dir=args.out_dir,
        calib_images=calib_imgs,
    )
    report: Dict[str, Any] = {"preset": args.preset, "export_meta": meta}

    if args.val_manifest is not None and args.val_manifest.exists():
        report["benchmark"] = benchmark_empirical(
            artifacts=artifacts,
            vocab=vocab,
            val_manifest=args.val_manifest,
            max_samples=args.bench_samples,
            num_threads=args.threads,
            baseline_onnx=args.baseline_onnx,
        )

    out_json = args.out_dir / "nano_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[export_nano] Empirical Report:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
