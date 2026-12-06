"""Deterministic diagnostic benchmark for Meetei Mayek Til (`ꯇ`), `ꯇꯜ -> ꯋ`, and `ꯇ -> ꯈ` confusions.

Evaluates either a PyTorch checkpoint (`--checkpoint`) or an exported Mobile ONNX INT8 model
(`--onnx-path`) on:
1. A deterministic 400-line multi-font stress suite (100 lines per font family:
   `NotoSansMeeteiMayek`, `Eeyek`, `RATHA_Newspaper`, `Rathayek_MV`) covering `ꯇꯜ` vs `ꯋ`,
   `ꯇ` vs `ꯈ`, all 8 `ꯇ + Lonsum` pairs, and authentic Manipuri newspaper clauses.
2. Optional held-out real clippings (`--clippings-dir` + `--dbnet-onnx`) using the exact Android
   pipeline mirror (`scripts/verify_mobile_pipeline.py`) to inspect every line containing
   `ꯇ`, `ꯇꯜ`, `ꯋ`, or `ꯈ`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from mayek_ocr.data.corpus_builder import (
    KHOU_CHAR,
    LAI_LONSUM_CHAR,
    TIL_CHAR,
    WAI_CHAR,
    generate_til_confusable_drills,
)
from mayek_ocr.data.synth_printed import build_font_specs, ensure_fonts, render_synthetic_line
from mayek_ocr.training.decode import compute_ocr_metrics
from mayek_ocr.unicode_grammar import MeeteiMayekVocab

TIL_LAIL = TIL_CHAR + LAI_LONSUM_CHAR
DIL_CHAR = "\uabd7"
STRESS_PROFILES = ("newsprint", "textbook_photo", "mv_subtitle", "clean_print")
STRESS_PROFILE_WEIGHTS = (0.50, 0.20, 0.15, 0.15)


def _levenshtein_edit_spans(ref: str, pred: str) -> List[Tuple[str, str]]:
    """Exact minimum-edit-distance alignment returning contiguous non-equal `(ref_span, pred_span)` pairs."""
    n, m = len(ref), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        rc = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == pred[j - 1] else 1
            a = prev[j] + 1
            b = row[j - 1] + 1
            c = prev[j - 1] + cost
            row[j] = a if a <= b and a <= c else (b if b <= c else c)

    ops: List[Tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == pred[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("eq", ref[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", ref[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", pred[j - 1]))
            j -= 1
    ops.reverse()

    spans: List[Tuple[str, str]] = []
    r_buf: List[str] = []
    p_buf: List[str] = []
    for tag, rc, pc in ops:
        if tag == "eq":
            if r_buf or p_buf:
                spans.append(("".join(r_buf), "".join(p_buf)))
                r_buf, p_buf = [], []
        else:
            if rc:
                r_buf.append(rc)
            if pc:
                p_buf.append(pc)
    if r_buf or p_buf:
        spans.append(("".join(r_buf), "".join(p_buf)))
    return spans


def align_confusions(ref: str, pred: str) -> Dict[str, int]:
    """Compute exact Levenshtein-aligned confusion counts for `ꯇ <-> ꯈ` and `ꯇꯜ <-> ꯋ`."""
    stats = {
        "til_total": ref.count(TIL_CHAR),
        "khou_total": ref.count(KHOU_CHAR),
        "wai_total": ref.count(WAI_CHAR),
        "dil_total": ref.count(DIL_CHAR),
        "til_lail_total": ref.count(TIL_LAIL),
        "til_to_khou": 0,
        "khou_to_til": 0,
        "til_to_wai": 0,
        "til_to_dil": 0,
        "til_to_other": 0,
        "til_lail_to_wai": 0,
        "wai_to_til_lail": 0,
    }
    for r_seg, p_seg in _levenshtein_edit_spans(ref, pred):
        # Check 2-to-1 `ꯇꯜ -> ꯋ` collapse and reverse 1-to-2 `ꯋ -> ꯇꯜ` false split
        if TIL_LAIL in r_seg and WAI_CHAR in p_seg:
            c = min(r_seg.count(TIL_LAIL), p_seg.count(WAI_CHAR))
            stats["til_lail_to_wai"] += c
        if WAI_CHAR in r_seg and TIL_LAIL in p_seg:
            c = min(r_seg.count(WAI_CHAR), p_seg.count(TIL_LAIL))
            stats["wai_to_til_lail"] += c

        # Character-level `ꯇ <-> ꯈ`, `ꯇ -> ꯋ`, `ꯇ -> ꯗ` substitutions
        if len(r_seg) == len(p_seg):
            for rc, pc in zip(r_seg, p_seg):
                if rc == TIL_CHAR and pc == KHOU_CHAR:
                    stats["til_to_khou"] += 1
                elif rc == KHOU_CHAR and pc == TIL_CHAR:
                    stats["khou_to_til"] += 1
                elif rc == TIL_CHAR and pc == WAI_CHAR:
                    stats["til_to_wai"] += 1
                elif rc == TIL_CHAR and pc == DIL_CHAR:
                    stats["til_to_dil"] += 1
                elif rc == TIL_CHAR and pc != TIL_CHAR:
                    stats["til_to_other"] += 1
        else:
            if TIL_CHAR in r_seg:
                if KHOU_CHAR in p_seg and TIL_LAIL not in r_seg:
                    stats["til_to_khou"] += min(r_seg.count(TIL_CHAR), p_seg.count(KHOU_CHAR))
                elif WAI_CHAR in p_seg and TIL_LAIL not in r_seg:
                    stats["til_to_wai"] += min(r_seg.count(TIL_CHAR), p_seg.count(WAI_CHAR))
                elif DIL_CHAR in p_seg and TIL_LAIL not in r_seg:
                    stats["til_to_dil"] += min(r_seg.count(TIL_CHAR), p_seg.count(DIL_CHAR))
                elif not (TIL_LAIL in r_seg and WAI_CHAR in p_seg):
                    stats["til_to_other"] += r_seg.count(TIL_CHAR)
            if KHOU_CHAR in r_seg and TIL_CHAR in p_seg:
                stats["khou_to_til"] += min(r_seg.count(KHOU_CHAR), p_seg.count(TIL_CHAR))
    return stats


def _merge_stats(acc: Dict[str, int], cur: Dict[str, int]) -> None:
    for k, v in cur.items():
        acc[k] = acc.get(k, 0) + v


def _summarize_stats(stats: Dict[str, int], preds: Sequence[str], refs: Sequence[str]) -> Dict[str, Any]:
    ocr = compute_ocr_metrics(preds, refs)
    til_tot = max(1, stats["til_total"])
    khou_tot = max(1, stats["khou_total"])
    wai_tot = max(1, stats["wai_total"])
    tl_tot = max(1, stats["til_lail_total"])
    return {
        "n_lines": len(refs),
        "char_acc": round(ocr["char_acc"], 5),
        "cer": round(ocr["cer"], 5),
        "diac_er": round(ocr["diacritic_er"], 5),
        "counts": dict(stats),
        "rates": {
            "til_to_khou_pct": round(100.0 * stats["til_to_khou"] / til_tot, 3),
            "khou_to_til_pct": round(100.0 * stats["khou_to_til"] / khou_tot, 3),
            "til_to_wai_pct": round(100.0 * stats["til_to_wai"] / til_tot, 3),
            "til_to_dil_pct": round(100.0 * stats["til_to_dil"] / til_tot, 3),
            "til_to_other_pct": round(100.0 * stats["til_to_other"] / til_tot, 3),
            "til_lail_to_wai_pct": round(100.0 * stats["til_lail_to_wai"] / tl_tot, 3),
            "wai_to_til_lail_pct": round(100.0 * stats["wai_to_til_lail"] / wai_tot, 3),
        },
    }


def _load_predictor(
    vocab: MeeteiMayekVocab,
    checkpoint: Optional[Path],
    config_path: Path,
    preset: str,
    onnx_path: Optional[Path],
):
    if onnx_path is not None:
        from verify_mobile_pipeline import MayekFormerMirror  # type: ignore

        mirror = MayekFormerMirror(onnx_path, vocab)

        def _predict_onnx(pil_img: Image.Image) -> Tuple[str, float]:
            txt, conf, _, _ = mirror.recognize(pil_img, median_pad=True, auto_dark_invert=True, dynamic_w32=True)
            return txt, conf

        return _predict_onnx, f"onnx:{onnx_path.name}"

    assert checkpoint is not None, "Must specify either --checkpoint or --onnx-path"
    import torch
    import yaml
    from mayek_ocr.data.dataset import pick_width_bucket, preprocess_line_image
    from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MayekFormer2D(MayekFormerConfig.from_dict(cfg, preset=preset), vocab).to(device).eval()
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state", ckpt), strict=False)
    buckets = tuple(cfg["model"]["width_buckets"])

    @torch.no_grad()
    def _predict_pt(pil_img: Image.Image) -> Tuple[str, float]:
        scale = 64.0 / max(pil_img.height, 1)
        nw = max(8, int(round(pil_img.width * scale)))
        bw = pick_width_bucket(nw, buckets)
        x = preprocess_line_image(pil_img, target_height=64, bucket_width=bw).unsqueeze(0).to(device)
        texts, _, confs = model.predict_fast_ctc(x)
        c = float(np.mean(confs[0])) if confs[0] else 0.0
        return texts[0], c

    return _predict_pt, f"pytorch:{checkpoint.name}"


def run_stress_suite(
    predict_fn,
    fonts_dir: Path,
    extra_fonts_dir: Optional[Path] = None,
    lines_per_family: int = 100,
    seed: int = 221,
) -> Dict[str, Any]:
    vocab = MeeteiMayekVocab()
    font_paths = ensure_fonts(fonts_dir, extra_fonts_dir)
    all_specs = build_font_specs(font_paths)
    by_family: Dict[str, List] = {}
    for sp in all_specs:
        by_family.setdefault(sp.family, []).append(sp)

    drills = generate_til_confusable_drills(vocab, count=lines_per_family * 2, seed=seed)
    base_lines = list(dict.fromkeys(drills))[:lines_per_family]

    rng = random.Random(seed)
    font_cache: Dict[Tuple[str, int, bool], Any] = {}

    overall_preds: List[str] = []
    overall_refs: List[str] = []
    overall_stats: Dict[str, int] = {}
    per_family: Dict[str, Any] = {}
    sample_errors: List[Dict[str, str]] = []

    eval_groups: List[Tuple[str, List, Optional[bool]]] = [
        (fam, by_family[fam], False if fam in ("RATHA_Newspaper", "Rathayek_MV") else None)
        for fam in sorted(by_family.keys())
    ]
    if "RATHA_Newspaper" in by_family:
        eval_groups.append(("RATHA_Allograph_B", by_family["RATHA_Newspaper"], True))

    for fam, fam_specs, force_b in eval_groups:
        fam_preds: List[str] = []
        fam_refs: List[str] = []
        fam_stats: Dict[str, int] = {}

        for text in base_lines:
            profile = rng.choices(STRESS_PROFILES, weights=STRESS_PROFILE_WEIGHTS, k=1)[0]
            img, _ = render_synthetic_line(
                text=text,
                font_cache=font_cache,
                font_paths=[s.path for s in fam_specs],
                rng=rng,
                profile=profile,
                font_specs=fam_specs,
                force_til_allograph_b=force_b,
            )
            pred, conf = predict_fn(img)
            st = align_confusions(text, pred)
            _merge_stats(fam_stats, st)
            _merge_stats(overall_stats, st)
            fam_preds.append(pred)
            fam_refs.append(text)
            overall_preds.append(pred)
            overall_refs.append(text)

            has_err = (
                st["til_lail_to_wai"] > 0
                or st["til_to_khou"] > 0
                or st["til_to_wai"] > 0
                or st["til_to_dil"] > 0
                or st["khou_to_til"] > 0
                or st["wai_to_til_lail"] > 0
            )
            if has_err and len(sample_errors) < 30:
                sample_errors.append({
                    "family": fam,
                    "profile": profile,
                    "conf": f"{conf:.4f}",
                    "ref": text,
                    "pred": pred,
                })

        per_family[fam] = _summarize_stats(fam_stats, fam_preds, fam_refs)

    return {
        "overall": _summarize_stats(overall_stats, overall_preds, overall_refs),
        "by_family": per_family,
        "sample_errors": sample_errors,
    }


def run_clippings_probe(
    predict_fn,
    clippings_dir: Path,
    dbnet_onnx: Path,
) -> Dict[str, Any]:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from verify_mobile_pipeline import DbNetDetectorMirror  # type: ignore

    det = DbNetDetectorMirror(dbnet_onnx)
    out: Dict[str, Any] = {}
    targets = {TIL_CHAR, KHOU_CHAR, WAI_CHAR}
    for p in sorted(clippings_dir.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        img = Image.open(p).convert("RGB")
        boxes = det.detect_boxes(img)
        lines: List[Dict[str, Any]] = []
        til_lines: List[Dict[str, Any]] = []
        for idx, b in enumerate(boxes):
            crop = img.crop((b.x0, b.y0, b.x1, b.y1))
            txt, conf = predict_fn(crop)
            rec = {"idx": idx, "col": b.column_id, "conf": round(conf, 4), "text": txt}
            lines.append(rec)
            if any(ch in txt for ch in targets):
                til_lines.append(rec)
        out[p.name] = {
            "n_boxes": len(boxes),
            "til_count": sum(r["text"].count(TIL_CHAR) for r in lines),
            "til_lail_count": sum(r["text"].count(TIL_LAIL) for r in lines),
            "wai_count": sum(r["text"].count(WAI_CHAR) for r in lines),
            "khou_count": sum(r["text"].count(KHOU_CHAR) for r in lines),
            "lines_with_til_khou_wai": til_lines,
        }
    return out


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))

    parser = argparse.ArgumentParser(description="Diagnose Til / Til+LaiL / Wai / Khou OCR confusions.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--onnx-path", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/mayekformer_2d.yaml"))
    parser.add_argument("--preset", type=str, default="phase1_v21")
    parser.add_argument("--fonts-dir", type=Path, required=True)
    parser.add_argument("--extra-fonts-dir", type=Path, default=None)
    parser.add_argument("--lines-per-family", type=int, default=100)
    parser.add_argument("--clippings-dir", type=Path, default=None)
    parser.add_argument("--dbnet-onnx", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    vocab = MeeteiMayekVocab()
    predict_fn, backend_label = _load_predictor(
        vocab, args.checkpoint, args.config, args.preset, args.onnx_path
    )
    print(f"[diagnose_confusables] Running stress suite ({args.lines_per_family}/family) on {backend_label}...")
    stress = run_stress_suite(
        predict_fn,
        fonts_dir=args.fonts_dir,
        extra_fonts_dir=args.extra_fonts_dir,
        lines_per_family=args.lines_per_family,
    )

    report: Dict[str, Any] = {"backend": backend_label, "stress_suite": stress}
    ov = stress["overall"]
    print(
        f"  OVERALL ({ov['n_lines']} lines): CharAcc={ov['char_acc']*100:.2f}% | "
        f"ꯇꯜ->ꯋ={ov['rates']['til_lail_to_wai_pct']:.2f}% ({ov['counts']['til_lail_to_wai']}/{ov['counts']['til_lail_total']}) | "
        f"ꯇ->ꯋ={ov['rates']['til_to_wai_pct']:.2f}% | ꯇ->ꯈ={ov['rates']['til_to_khou_pct']:.2f}% | "
        f"ꯇ->ꯗ={ov['rates']['til_to_dil_pct']:.2f}% | ꯈ->ꯇ={ov['rates']['khou_to_til_pct']:.2f}% | "
        f"ꯋ->ꯇꯜ={ov['rates']['wai_to_til_lail_pct']:.2f}%"
    )
    for fam, fdata in stress["by_family"].items():
        r = fdata["rates"]
        print(
            f"  - {fam:20s}: Acc={fdata['char_acc']*100:.2f}% | "
            f"ꯇꯜ->ꯋ={r['til_lail_to_wai_pct']:.2f}% | ꯇ->ꯋ={r['til_to_wai_pct']:.2f}% | "
            f"ꯇ->ꯈ={r['til_to_khou_pct']:.2f}% | ꯇ->ꯗ={r['til_to_dil_pct']:.2f}% | "
            f"ꯈ->ꯇ={r['khou_to_til_pct']:.2f}%"
        )

    if args.clippings_dir is not None and args.clippings_dir.exists() and args.dbnet_onnx is not None and args.dbnet_onnx.exists():
        print(f"[diagnose_confusables] Probing held-out clippings in {args.clippings_dir}...")
        report["clippings"] = run_clippings_probe(predict_fn, args.clippings_dir, args.dbnet_onnx)
        for name, cdata in report["clippings"].items():
            print(
                f"  - {name}: boxes={cdata['n_boxes']} | ꯇ={cdata['til_count']} | "
                f"ꯇꯜ={cdata['til_lail_count']} | ꯋ={cdata['wai_count']} | ꯈ={cdata['khou_count']}"
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[diagnose_confusables] Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
