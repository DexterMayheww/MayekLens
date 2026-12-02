"""Side-by-side Phase 0 (`week1_poc`) vs Phase 1 (`phase1_v21`) OCR benchmark on real clippings.

Uses RapidOCR PP-OCRv4 DBNet line detection (matching the Android mobile pipeline!) with
`pad_top = max(7, int(line_h * 0.26))` headroom so high Nung (ꯪ) diacritics are preserved,
then runs both checkpoints on identical line crops and saves a Markdown + JSON comparison report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.postprocess import filter_meetei_noise_lines, group_lines_to_paragraphs_and_sentences
from mayek_ocr.unicode_grammar import MeeteiMayekVocab

Box = Tuple[int, int, int, int]


def detect_dbnet_boxes(img_rgb: np.ndarray, det_engine) -> List[Box]:
    h, w = img_rgb.shape[:2]
    res, _ = det_engine(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    boxes: List[Box] = []
    if res:
        for item in res:
            poly = np.asarray(item[0], dtype=np.float32)
            x0, y0 = int(np.floor(poly[:, 0].min())), int(np.floor(poly[:, 1].min()))
            x1, y1 = int(np.ceil(poly[:, 0].max())), int(np.ceil(poly[:, 1].max()))
            line_h = max(1, y1 - y0)
            pad_top = max(7, int(line_h * 0.26))
            pad_bot = max(4, int(line_h * 0.14))
            pad_side = max(4, int(line_h * 0.16))
            bx0 = max(0, x0 - pad_side)
            by0 = max(0, y0 - pad_top)
            bx1 = min(w, x1 + pad_side)
            by1 = min(h, y1 + pad_bot)
            if bx1 - bx0 >= 10 and by1 - by0 >= 10:
                boxes.append((bx0, by0, bx1, by1))
    if not boxes:
        boxes = [(0, 0, w, h)]
    boxes.sort(key=lambda b: (b[1] // 24, b[0]))
    return boxes


def _prep_crop(crop_rgb: np.ndarray, target_h: int = 64, buckets=(128, 256, 384, 512, 768)) -> torch.Tensor:
    pil = Image.fromarray(crop_rgb)
    scale = target_h / max(pil.height, 1)
    nw = min(buckets[-1], max(16, int(round(pil.width * scale))))
    bw = next((b for b in buckets if nw <= b), buckets[-1])
    resized = pil.resize((nw, target_h), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (bw, target_h), (255, 255, 255))
    canvas.paste(resized, (0, 0))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def load_model(ckpt_path: Path, cfg_path: Path, preset: str, device: torch.device) -> MayekFormer2D:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    vocab = MeeteiMayekVocab()
    model = MayekFormer2D(MayekFormerConfig.from_dict(cfg, preset=preset), vocab).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state", ckpt), strict=False)
    return model


@torch.no_grad()
def run_on_boxes(
    model: MayekFormer2D,
    img_rgb: np.ndarray,
    boxes: List[Box],
    device: torch.device,
) -> Dict[str, object]:
    texts: List[str] = []
    confs: List[float] = []
    for x0, y0, x1, y1 in boxes:
        crop = img_rgb[y0:y1, x0:x1]
        tensor = _prep_crop(crop).to(device)
        pred_texts, _, tok_confs = model.predict_fast_ctc(tensor)
        t = pred_texts[0]
        c = float(np.mean(tok_confs[0])) if tok_confs[0] else 0.0
        texts.append(t)
        confs.append(c)

    fb, ft, fc = filter_meetei_noise_lines(boxes, texts, confs, enabled=True)
    _, sentences = group_lines_to_paragraphs_and_sentences(fb, ft, fc)
    joined = "\n".join(s.text for s in sentences) if sentences else "\n".join(ft)
    mtei_chars = sum(1 for ch in joined if "\uABC0" <= ch <= "\uABEF")
    mean_conf = float(np.mean(fc)) if fc else 0.0
    return {
        "lines_detected": len(boxes),
        "lines_kept": len(ft),
        "mean_conf": round(mean_conf, 4),
        "meetei_letters": mtei_chars,
        "text": joined,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 0 vs Phase 1 on real clippings.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--phase0-ckpt", type=Path, required=True)
    parser.add_argument("--phase1-ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/mayekformer_2d.yaml"))
    parser.add_argument("--out-json", type=Path, default=Path("/content/work/clippings_benchmark.json"))
    args = parser.parse_args()

    from rapidocr_onnxruntime import RapidOCR

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = RapidOCR(use_det=True, use_cls=False, use_rec=False)
    m0 = load_model(args.phase0_ckpt, args.config, "week1_poc", device)
    m1 = load_model(args.phase1_ckpt, args.config, "phase1_v21", device)

    imgs = sorted(
        p for p in args.images_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    results = {}
    for p in imgs:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        boxes = detect_dbnet_boxes(rgb, det)
        r0 = run_on_boxes(m0, rgb, boxes, device)
        r1 = run_on_boxes(m1, rgb, boxes, device)
        results[p.name] = {"phase0": r0, "phase1": r1}
        print(f"\n=== {p.name} ({len(boxes)} boxes) ===")
        print(f"  Phase 0 (conf={r0['mean_conf']:.2%}, mtei={r0['meetei_letters']}): {str(r0['text'])[:160]}")
        print(f"  Phase 1 (conf={r1['mean_conf']:.2%}, mtei={r1['meetei_letters']}): {str(r1['text'])[:160]}")

    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report -> {args.out_json}")


if __name__ == "__main__":
    main()
