"""HarfBuzz-Shaped Synthetic Meetei Mayek Printed/Photo/Signboard Line Generator.

Generates realistic multi-domain line images directly on Colab NVMe (`/content/work/`)
using Pillow + libraqm (HarfBuzz) across Noto Sans Meetei Mayek weights and any extra
custom .ttf fonts placed in `--extra-fonts-dir`.

Produces:
- `train/manifest.jsonl` + PNGs (domain_id: 0=clean_print, 1=textbook_photo, 2=signboard_wild)
- `val/manifest.jsonl` + PNGs
- `qa_contact_sheet.png` (20 random lines with ground-truth labels for instant visual QA)
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

DEFAULT_FONT_URLS: Dict[str, str] = {
    "NotoSansMeeteiMayek-Regular.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-Regular.ttf"
    ),
    "NotoSansMeeteiMayek-Medium.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-Medium.ttf"
    ),
    "NotoSansMeeteiMayek-SemiBold.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-SemiBold.ttf"
    ),
    "NotoSansMeeteiMayek-Bold.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-Bold.ttf"
    ),
}

from mayek_ocr.unicode_grammar import NATIVE_56_SET

DOMAIN_CLEAN = 0
DOMAIN_TEXTBOOK = 1
DOMAIN_SIGNBOARD = 2

FALLBACK_LATIN_FONTS: Tuple[str, ...] = (
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def _find_latin_fallback_font() -> Optional[Path]:
    for cand in FALLBACK_LATIN_FONTS:
        p = Path(cand)
        if p.exists():
            return p
    return None


def _split_script_runs(text: str) -> List[Tuple[str, bool]]:
    """Split text into contiguous (segment, is_mtei) runs so HarfBuzz shapes full Meetei Mayek
    clusters while ASCII punctuation/digits render cleanly via a Latin fallback font (zero tofu)."""
    runs: List[Tuple[str, bool]] = []
    if not text:
        return runs
    buf: List[str] = []
    cur_mtei = text[0] in NATIVE_56_SET or text[0] == " "
    for ch in text:
        is_m = (ch in NATIVE_56_SET) or (ch == " " and cur_mtei)
        if is_m != cur_mtei and buf:
            runs.append(("".join(buf), cur_mtei))
            buf = [ch]
            cur_mtei = is_m
        else:
            buf.append(ch)
    if buf:
        runs.append(("".join(buf), cur_mtei))
    return runs


def _measure_and_draw_runs(
    runs: List[Tuple[str, bool]],
    mtei_font: ImageFont.FreeTypeFont,
    latin_font: Optional[ImageFont.FreeTypeFont],
    bg_rgb: Tuple[int, int, int],
    fg_rgb: Tuple[int, int, int],
    pad_x: int,
    pad_top: int,
    pad_bot: int,
) -> Image.Image:
    """Measure and render mixed Meetei Mayek + ASCII runs aligned on a shared baseline."""
    dummy = Image.new("RGB", (32, 32), bg_rgb)
    dd = ImageDraw.Draw(dummy)

    seg_advances: List[float] = []
    min_y, max_y = 0, 0
    total_w = 0.0
    for seg, is_mtei in runs:
        fnt = mtei_font if (is_mtei or latin_font is None) else latin_font
        bb = dd.textbbox((0, 0), seg, font=fnt, anchor="ls")
        min_y = min(min_y, bb[1])
        max_y = max(max_y, bb[3])
        adv = max(float(dd.textlength(seg, font=fnt)), float(bb[2] - bb[0]))
        seg_advances.append(adv)
        total_w += adv

    tw = max(8, int(round(total_w)))
    th = max(8, max_y - min_y)
    cw = tw + 2 * pad_x
    ch = th + pad_top + pad_bot
    baseline_y = pad_top - min_y

    canvas = Image.new("RGB", (cw, ch), bg_rgb)
    draw = ImageDraw.Draw(canvas)
    cursor_x = float(pad_x)
    for (seg, is_mtei), adv in zip(runs, seg_advances):
        fnt = mtei_font if (is_mtei or latin_font is None) else latin_font
        draw.text((cursor_x, baseline_y), seg, font=fnt, fill=fg_rgb, anchor="ls")
        cursor_x += adv
    return canvas


def ensure_fonts(fonts_dir: Path, extra_fonts_dir: Optional[Path] = None) -> List[Path]:
    fonts_dir.mkdir(parents=True, exist_ok=True)
    font_paths: List[Path] = []
    for fname, url in DEFAULT_FONT_URLS.items():
        fp = fonts_dir / fname
        if not fp.exists() or fp.stat().st_size < 10_000:
            urllib.request.urlretrieve(url, str(fp))
        font_paths.append(fp)

    if extra_fonts_dir is not None and extra_fonts_dir.exists():
        for ext in ("*.ttf", "*.otf"):
            for fp in sorted(extra_fonts_dir.glob(ext)):
                if fp not in font_paths:
                    font_paths.append(fp)
    return font_paths


def _load_font(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    if features.check("raqm"):
        return ImageFont.truetype(str(font_path), size=size, layout_engine=ImageFont.Layout.RAQM)
    return ImageFont.truetype(str(font_path), size=size)


def _apply_perspective_tilt(img: np.ndarray, rng: random.Random, max_frac: float = 0.06) -> np.ndarray:
    h, w = img.shape[:2]
    dx = w * max_frac * 0.35
    dy = h * max_frac
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32(
        [
            [rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - rng.uniform(0, dx), h - rng.uniform(0, dy)],
            [rng.uniform(0, dx), h - rng.uniform(0, dy)],
        ]
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    border = tuple(int(c) for c in np.median(img[:3, :, :].reshape(-1, 3), axis=0))
    return cv2.warpPerspective(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def _apply_lighting_gradient(img: np.ndarray, rng: random.Random, strength: float = 0.28) -> np.ndarray:
    h, w = img.shape[:2]
    axis = rng.choice(["x", "y", "diag"])
    if axis == "x":
        grad = np.linspace(1.0 - strength, 1.0 + strength * 0.4, w, dtype=np.float32)[None, :]
        grad = np.repeat(grad, h, axis=0)
    elif axis == "y":
        grad = np.linspace(1.0 - strength, 1.0 + strength * 0.4, h, dtype=np.float32)[:, None]
        grad = np.repeat(grad, w, axis=1)
    else:
        gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad = 1.0 - strength * 0.7 + strength * (gx * 0.6 + gy * 0.4)
    if rng.random() < 0.5:
        grad = grad[:, ::-1]
    out = np.clip(img.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)
    return out


def _apply_jpeg_compression(pil_img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_synthetic_line(
    text: str,
    font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont],
    font_paths: Sequence[Path],
    rng: random.Random,
    profile: str = "textbook_photo",
    target_height: int = 64,
    max_width: int = 768,
) -> Tuple[Image.Image, int]:
    """Render one Meetei Mayek line with HarfBuzz shaping and realistic camera/signboard degradation."""
    font_path = rng.choice(font_paths)
    font_size = rng.choice([28, 32, 36, 40, 44])
    key = (str(font_path), font_size)
    if key not in font_cache:
        font_cache[key] = _load_font(font_path, font_size)
    font = font_cache[key]

    latin_path = _find_latin_fallback_font()
    latin_font: Optional[ImageFont.FreeTypeFont] = None
    if latin_path is not None:
        lkey = (str(latin_path), font_size)
        if lkey not in font_cache:
            font_cache[lkey] = _load_font(latin_path, font_size)
        latin_font = font_cache[lkey]

    # Pick realistic foreground/background palette by domain profile
    if profile == "clean_print":
        domain_id = DOMAIN_CLEAN
        bg_val = rng.randint(242, 255)
        bg_rgb = (bg_val, bg_val, bg_val)
        fg_val = rng.randint(10, 45)
        fg_rgb = (fg_val, fg_val, fg_val)
    elif profile == "textbook_photo":
        domain_id = DOMAIN_TEXTBOOK
        # Warm newsprint / BOSEM textbook paper tones
        base = rng.randint(215, 248)
        bg_rgb = (
            min(255, base + rng.randint(-5, 8)),
            min(255, base + rng.randint(-8, 4)),
            max(180, base - rng.randint(2, 24)),
        )
        fg_v = rng.randint(15, 70)
        fg_rgb = (fg_v + rng.randint(0, 12), fg_v + rng.randint(0, 10), fg_v + rng.randint(0, 15))
    else:
        domain_id = DOMAIN_SIGNBOARD
        # Authentic Imphal signboard palettes (blue/white, yellow/black, green/white, red/white, white/blue)
        palettes = [
            ((18, 62, 130), (245, 248, 252)),   # Govt blue sign, white text
            ((242, 205, 42), (22, 24, 28)),     # Yellow road sign, black text
            ((22, 102, 58), (245, 248, 245)),   # Highway green sign, white text
            ((165, 28, 32), (250, 248, 245)),   # Red shopfront, white text
            ((242, 244, 248), (18, 42, 115)),   # White board, navy text
            ((30, 34, 42), (240, 215, 70)),     # Dark board, gold text
        ]
        bg_rgb, fg_rgb = rng.choice(palettes)
        # Slight color jitter
        bg_rgb = tuple(int(np.clip(c + rng.randint(-15, 15), 0, 255)) for c in bg_rgb)
        fg_rgb = tuple(int(np.clip(c + rng.randint(-15, 15), 0, 255)) for c in fg_rgb)

    # Render script-segmented runs (NotoSansMeeteiMayek via HarfBuzz + Latin fallback for ASCII digits/punct -> zero tofu!)
    pad_x = rng.randint(12, 22)
    pad_top = rng.randint(12, 20)
    pad_bot = rng.randint(12, 20)
    runs = _split_script_runs(text)
    canvas = _measure_and_draw_runs(
        runs=runs,
        mtei_font=font,
        latin_font=latin_font,
        bg_rgb=bg_rgb,
        fg_rgb=fg_rgb,
        pad_x=pad_x,
        pad_top=pad_top,
        pad_bot=pad_bot,
    )

    arr = np.array(canvas)

    # Apply perspective tilt BEFORE lighting gradient so border edges blend seamlessly (no wedge seam)
    if profile == "textbook_photo":
        if rng.random() < 0.60:
            arr = _apply_perspective_tilt(arr, rng, max_frac=rng.uniform(0.02, 0.07))
        noise = np.random.normal(0, rng.uniform(2.0, 6.5), arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if rng.random() < 0.75:
            arr = _apply_lighting_gradient(arr, rng, strength=rng.uniform(0.12, 0.28))
    elif profile == "signboard_wild":
        if rng.random() < 0.80:
            arr = _apply_perspective_tilt(arr, rng, max_frac=rng.uniform(0.03, 0.11))
        noise = np.random.normal(0, rng.uniform(4.0, 10.0), arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if rng.random() < 0.85:
            arr = _apply_lighting_gradient(arr, rng, strength=rng.uniform(0.18, 0.35))

    pil_img = Image.fromarray(arr)

    # Aspect-preserving resize to target_height=64 (clamped to max_width=768)
    scale = target_height / max(pil_img.height, 1)
    new_w = max(24, min(max_width, int(round(pil_img.width * scale))))
    pil_img = pil_img.resize((new_w, target_height), resample=Image.Resampling.BICUBIC)

    if profile != "clean_print":
        if rng.random() < 0.35:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.85)))
        if rng.random() < 0.65:
            pil_img = _apply_jpeg_compression(pil_img, quality=rng.randint(45, 88))

    return pil_img, domain_id


def generate_dataset_split(
    lines_file: Path,
    out_dir: Path,
    font_paths: Sequence[Path],
    profile_weights: Tuple[float, float, float] = (0.20, 0.50, 0.30),
    target_height: int = 64,
    max_width: int = 768,
    seed: int = 42,
    save_qa_sheet: bool = False,
) -> Path:
    rng = random.Random(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    lines = [ln.strip() for ln in lines_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    profiles = ["clean_print", "textbook_photo", "signboard_wild"]
    font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}

    manifest_path = out_dir / "manifest.jsonl"
    qa_samples: List[Tuple[Image.Image, str]] = []

    with open(manifest_path, "w", encoding="utf-8") as mf:
        for idx, text in enumerate(lines):
            profile = rng.choices(profiles, weights=profile_weights, k=1)[0]
            img, domain_id = render_synthetic_line(
                text=text,
                font_cache=font_cache,
                font_paths=font_paths,
                rng=rng,
                profile=profile,
                target_height=target_height,
                max_width=max_width,
            )
            rel_name = f"images/{idx:06d}.jpg"
            img.save(out_dir / rel_name, format="JPEG", quality=92)
            rec = {
                "image": rel_name,
                "text": text,
                "width": img.width,
                "height": img.height,
                "domain_id": domain_id,
                "profile": profile,
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if save_qa_sheet and len(qa_samples) < 20:
                qa_samples.append((img.copy(), text))

    if save_qa_sheet and qa_samples:
        sheet_w = max_width + 24
        row_h = target_height + 14
        sheet = Image.new("RGB", (sheet_w, row_h * len(qa_samples) + 16), (245, 246, 248))
        for i, (im, _) in enumerate(qa_samples):
            sheet.paste(im, (12, 8 + i * row_h))
        sheet.save(out_dir / "qa_contact_sheet.png")

    print(f"[synth_printed] Rendered {len(lines)} lines -> {manifest_path} (raqm={features.check('raqm')})")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HarfBuzz synthetic Meetei Mayek line dataset.")
    parser.add_argument("--train-lines", type=Path, required=True)
    parser.add_argument("--val-lines", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fonts-dir", type=Path, required=True)
    parser.add_argument("--extra-fonts-dir", type=Path, default=None)
    args = parser.parse_args()

    if not features.check("raqm"):
        print("[synth_printed] WARNING: Pillow libraqm (HarfBuzz) is NOT active! Install libraqm-dev for accurate Indic/Meetei shaping.")

    fonts = ensure_fonts(args.fonts_dir, args.extra_fonts_dir)
    generate_dataset_split(args.train_lines, args.out_dir / "train", fonts, seed=42, save_qa_sheet=True)
    generate_dataset_split(args.val_lines, args.out_dir / "val", fonts, seed=10042, save_qa_sheet=False)


if __name__ == "__main__":
    main()
