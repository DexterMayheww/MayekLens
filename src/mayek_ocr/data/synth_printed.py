"""Multi-Font, Legacy-Font, Newspaper & Music-Video Synthetic Meetei Mayek Line Generator.

Generates realistic multi-domain line images directly on Colab NVMe (`/content/work/`)
using Pillow + libraqm (HarfBuzz) across:
- Noto Sans Meetei Mayek (Thin..Black weights)
- SIL Eeyek Unicode (traditional calligraphic/newsprint style)
- Optional custom Unicode OR legacy ASCII-mapped `.ttf`/`.otf` fonts (`--extra-fonts-dir`)

Domain IDs (compatible with `num_domains=8` in MayekFormer-2D v2/v2.1):
- 0: clean_print      (crisp digital/document baseline)
- 1: textbook_photo   (warm paper, camera tilt, uneven lighting, blur, JPEG)
- 2: signboard_wild   (Imphal signboard palettes, perspective warp, glare)
- 3: newsprint        (condensed columns, halftone speckle, reverse bleed-through, column rules)
- 4: mv_subtitle      (2-5px stroke outlines, drop shadows/glow, gradient/neon fills, busy video BGs)
- 5: glyph_bank       (composed by `glyph_bank_synth.py` from 1-shot cropped glyphs)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from mayek_ocr.unicode_grammar import COMBINING_MARK_SET, NATIVE_56_SET

DEFAULT_FONT_URLS: Dict[str, str] = {
    "NotoSansMeeteiMayek-Thin.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-Thin.ttf"
    ),
    "NotoSansMeeteiMayek-Light.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-Light.ttf"
    ),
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
    "NotoSansMeeteiMayek-ExtraBold.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-ExtraBold.ttf"
    ),
    "NotoSansMeeteiMayek-Black.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/main/"
        "hinted/ttf/NotoSansMeeteiMayek/NotoSansMeeteiMayek-Black.ttf"
    ),
}

EEYEK_ZIP_URL = "https://github.com/silnrsi/font-eeyek/releases/download/v2.000/Eeyek-2.000.zip"
HLEYEK_ZIP_URLS: Tuple[str, ...] = (
    "https://e-pao.net/eyek/Fonts/HLeyekFont.zip",
    "http://eyek.e-pao.net/Fonts/HLeyekFont.zip",
)
SYSTEM_EEYEK_CANDIDATES: Tuple[str, ...] = (
    "/usr/share/fonts/truetype/eeyek/Eeyek-Regular.ttf",
    "/usr/share/fonts/truetype/eeyek/Eeyek.ttf",
    "/usr/share/fonts/truetype/eeyek/eeyek.ttf",
)

# Audited 56-char SIL Keyman `meitei_legacy` / Hueiyen Lanpao (RATHA99 / RATHA / rathayek) keymap.
# Note: `=` holds U+ABE2 (I Lonsum, `]` is empty tofu in all 3 TTFs), and ASCII 0-9/!/. map to
# Meetei digits/Cheikhei/Lum inside these TTFs so raw ASCII 0-9/!/. are blocked from passthrough.
RATHA99_UNICODE_TO_LEGACY: Dict[str, str] = {
    "\uabc0": "s", "\uabc1": "K", "\uabc2": "m", "\uabc3": "a", "\uabc4": "w",
    "\uabc5": "e", "\uabc6": "v", "\uabc7": "f", "\uabc8": "S", "\uabc9": "Z",
    "\uabca": "F", "\uabcb": "_", "\uabcc": "\\", "\uabcd": "o", "\uabce": "B",
    "\uabcf": "T", "\uabd0": "W", "\uabd1": "[", "\uabd2": "x", "\uabd3": "C",
    "\uabd4": "j", "\uabd5": "q", "\uabd6": "c", "\uabd7": "r", "\uabd8": "X",
    "\uabd9": "R", "\uabda": "z",
    "\uabdb": "d", "\uabdc": "M", "\uabdd": "A", "\uabde": "N", "\uabdf": "E",
    "\uabe0": "G", "\uabe1": "i", "\uabe2": "=",
    "\uabe3": "O", "\uabe4": "g", "\uabe5": "k", "\uabe6": "l", "\uabe7": "y",
    "\uabe8": "b", "\uabe9": "p", "\uabea": "I",
    "\uabeb": "!", "\uabec": ".", "\uabed": "D",
    "\uabf0": "0", "\uabf1": "1", "\uabf2": "2", "\uabf3": "3", "\uabf4": "4",
    "\uabf5": "5", "\uabf6": "6", "\uabf7": "7", "\uabf8": "8", "\uabf9": "9",
}
RATHA99_FORBIDDEN_PASSTHROUGH: Tuple[str, ...] = tuple("0123456789!.")

DOMAIN_CLEAN = 0
DOMAIN_TEXTBOOK = 1
DOMAIN_SIGNBOARD = 2
DOMAIN_NEWSPRINT = 3
DOMAIN_MV_SUBTITLE = 4
DOMAIN_GLYPH_BANK = 5

PROFILE_NAMES: Tuple[str, ...] = (
    "clean_print",
    "textbook_photo",
    "signboard_wild",
    "newsprint",
    "mv_subtitle",
)
DEFAULT_PROFILE_WEIGHTS: Tuple[float, ...] = (0.10, 0.20, 0.15, 0.30, 0.25)

PROFILE_TO_DOMAIN: Dict[str, int] = {
    "clean_print": DOMAIN_CLEAN,
    "textbook_photo": DOMAIN_TEXTBOOK,
    "signboard_wild": DOMAIN_SIGNBOARD,
    "newsprint": DOMAIN_NEWSPRINT,
    "mv_subtitle": DOMAIN_MV_SUBTITLE,
}

FALLBACK_LATIN_FONTS: Tuple[str, ...] = (
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


# ---------------------------------------------------------------------------
# Legacy ASCII-Mapped Font Adapter & Balanced Font Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LegacyKeymap:
    """Translates canonical Meetei Mayek Unicode (U+ABC0-U+ABFF) into legacy ASCII font keystrokes.

    Place `<font_stem>.keymap.json` next to any legacy `.ttf`/`.otf` inside `--extra-fonts-dir`:
    ```json
    {
      "unicode_to_legacy": {"ꯀ": "k", "ꯥ": "a", ...},
      "pre_base_marks": ["ꯤ"]
    }
    ```
    """

    unicode_to_legacy: Dict[str, str]
    pre_base_marks: Tuple[str, ...] = ()
    forbidden_passthrough: Tuple[str, ...] = ()

    @classmethod
    def from_json(cls, path: Path) -> "LegacyKeymap":
        raw = json.loads(path.read_text(encoding="utf-8"))
        mapping = raw.get("unicode_to_legacy", raw)
        if not isinstance(mapping, dict):
            raise ValueError(f"Invalid keymap JSON in {path}")
        pre_marks = tuple(raw.get("pre_base_marks", ())) if isinstance(raw, dict) else ()
        forbidden = tuple(raw.get("forbidden_passthrough", ())) if isinstance(raw, dict) else ()
        return cls(
            unicode_to_legacy={str(k): str(v) for k, v in mapping.items()},
            pre_base_marks=pre_marks,
            forbidden_passthrough=forbidden,
        )

    def translate(self, text: str) -> Optional[str]:
        """Return legacy-encoded string, or None if any char cannot be rendered accurately."""
        if not text:
            return ""
        # Reorder visual pre-base vowel marks before their base consonant if requested by legacy font
        chars = list(text)
        if self.pre_base_marks:
            pre_set = set(self.pre_base_marks)
            reordered: List[str] = []
            for ch in chars:
                if ch in pre_set and reordered and reordered[-1] in NATIVE_56_SET and reordered[-1] not in COMBINING_MARK_SET:
                    base = reordered.pop()
                    reordered.append(ch)
                    reordered.append(base)
                else:
                    reordered.append(ch)
            seq = "".join(reordered)
        else:
            seq = text

        forbidden_set = set(self.forbidden_passthrough)
        max_key_len = max((len(k) for k in self.unicode_to_legacy), default=1)
        out: List[str] = []
        i = 0
        n = len(seq)
        while i < n:
            matched = False
            for span in range(min(max_key_len, n - i), 0, -1):
                sub = seq[i : i + span]
                if sub in self.unicode_to_legacy:
                    out.append(self.unicode_to_legacy[sub])
                    i += span
                    matched = True
                    break
            if matched:
                continue
            ch = seq[i]
            if ch in NATIVE_56_SET or ch in forbidden_set:
                # Never silently render unmapped Meetei codepoints as tofu or wrong ASCII digits/punct
                return None
            out.append(ch)
            i += 1
        return "".join(out)

    def split_legacy_runs(self, text: str) -> Optional[List[Tuple[str, bool]]]:
        """Translate Meetei Mayek characters into legacy font runs `(seg, True)` while splitting
        forbidden ASCII passthrough characters (e.g. `.`, `!`, `0-9` in RATHA99) into Latin fallback
        runs `(seg, False)` so lines with decimals/punctuation render cleanly in RATHA99 with zero drops."""
        if not text:
            return []
        chars = list(text)
        if self.pre_base_marks:
            pre_set = set(self.pre_base_marks)
            reordered: List[str] = []
            for ch in chars:
                if ch in pre_set and reordered and reordered[-1] in NATIVE_56_SET and reordered[-1] not in COMBINING_MARK_SET:
                    base = reordered.pop()
                    reordered.append(ch)
                    reordered.append(base)
                else:
                    reordered.append(ch)
            seq = "".join(reordered)
        else:
            seq = text

        forbidden_set = set(self.forbidden_passthrough)
        max_key_len = max((len(k) for k in self.unicode_to_legacy), default=1)
        runs: List[Tuple[str, bool]] = []
        buf: List[str] = []
        cur_is_legacy: Optional[bool] = None

        def _push(piece: str, is_leg: bool) -> None:
            nonlocal cur_is_legacy
            if cur_is_legacy is not None and cur_is_legacy != is_leg and buf:
                runs.append(("".join(buf), cur_is_legacy))
                buf.clear()
            cur_is_legacy = is_leg
            buf.append(piece)

        i = 0
        n = len(seq)
        while i < n:
            matched = False
            for span in range(min(max_key_len, n - i), 0, -1):
                sub = seq[i : i + span]
                if sub in self.unicode_to_legacy:
                    _push(self.unicode_to_legacy[sub], True)
                    i += span
                    matched = True
                    break
            if matched:
                continue
            ch = seq[i]
            if ch in NATIVE_56_SET:
                # Unmapped Meetei codepoint -> cannot render cleanly in this legacy font
                return None
            if ch in forbidden_set:
                _push(ch, False)
            else:
                _push(ch, True if cur_is_legacy is None else cur_is_legacy)
            i += 1

        if buf and cur_is_legacy is not None:
            runs.append(("".join(buf), cur_is_legacy))
        return runs


@dataclass(frozen=True)
class FontSpec:
    path: Path
    family: str
    keymap: Optional[LegacyKeymap] = None


def infer_font_family(font_path: Path) -> str:
    stem = font_path.stem
    low = stem.lower()
    if low.startswith("notosansmeeteimayek"):
        return "NotoSansMeeteiMayek"
    if low.startswith("eeyek"):
        return "Eeyek"
    if low == "rathayek":
        return "Rathayek_MV"
    if low.startswith("ratha"):
        return "RATHA_Newspaper"
    # Group weight variants like MyFont-Regular / MyFont-Bold under one family
    return stem.split("-")[0]


def build_font_specs(font_paths: Sequence[Path]) -> List[FontSpec]:
    """Wrap raw font paths into FontSpecs, loading `<stem>.keymap.json` or built-in Ratha99 keymap."""
    builtin_ratha = LegacyKeymap(
        unicode_to_legacy=RATHA99_UNICODE_TO_LEGACY,
        forbidden_passthrough=RATHA99_FORBIDDEN_PASSTHROUGH,
    )
    specs: List[FontSpec] = []
    for fp in font_paths:
        km_path = fp.with_suffix(".keymap.json")
        if not km_path.exists():
            km_path = fp.parent / f"{fp.stem}.keymap.json"
        if km_path.exists():
            keymap: Optional[LegacyKeymap] = LegacyKeymap.from_json(km_path)
        elif fp.stem.lower().startswith("ratha"):
            keymap = builtin_ratha
        else:
            keymap = None
        specs.append(FontSpec(path=fp, family=infer_font_family(fp), keymap=keymap))
    return specs


def sample_balanced_font(font_specs: Sequence[FontSpec], rng: random.Random) -> FontSpec:
    """Sample uniformly by font family first so non-Noto fonts (Eeyek/custom) are not drowned out."""
    by_family: Dict[str, List[FontSpec]] = {}
    for spec in font_specs:
        by_family.setdefault(spec.family, []).append(spec)
    family = rng.choice(list(by_family.keys()))
    return rng.choice(by_family[family])


def _ensure_eeyek_font(fonts_dir: Path) -> Optional[Path]:
    target = fonts_dir / "Eeyek-Regular.ttf"
    if target.exists() and target.stat().st_size > 10_000:
        return target
    for sys_cand in SYSTEM_EEYEK_CANDIDATES:
        p = Path(sys_cand)
        if p.exists() and p.stat().st_size > 10_000:
            return p
    # Download official SIL Eeyek v2.000 release archive and extract Eeyek-Regular.ttf
    zip_path = fonts_dir / "Eeyek-2.000.zip"
    try:
        urllib.request.urlretrieve(EEYEK_ZIP_URL, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                name_l = Path(member).name.lower()
                if "eeyek" in name_l and name_l.endswith(".ttf"):
                    target.write_bytes(zf.read(member))
                    break
        zip_path.unlink(missing_ok=True)
        if target.exists() and target.stat().st_size > 10_000:
            return target
    except Exception as exc:
        print(f"[synth_printed] Warning: could not download SIL Eeyek font -> {exc}")
        zip_path.unlink(missing_ok=True)
    return None


def _ensure_hleyek_fonts(fonts_dir: Path) -> List[Path]:
    """Ensure Hueiyen Lanpao & MV/Signboard fonts (RATHA99.TTF, RATHA.TTF, rathayek.TTF) are present."""
    expected = ["RATHA99.TTF", "RATHA.TTF", "rathayek.TTF"]
    found = [fonts_dir / n for n in expected if (fonts_dir / n).exists() and (fonts_dir / n).stat().st_size > 10_000]
    if len(found) == len(expected):
        return found

    # Also check bundled repo `fonts/` folder first before downloading
    repo_fonts = Path(__file__).resolve().parents[3] / "fonts"
    if repo_fonts.exists():
        copied: List[Path] = []
        for n in expected:
            src = repo_fonts / n
            if src.exists() and src.stat().st_size > 10_000:
                dst = fonts_dir / n
                if not dst.exists():
                    dst.write_bytes(src.read_bytes())
                copied.append(dst)
        if len(copied) == len(expected):
            return copied

    zip_path = fonts_dir / "HLeyekFont.zip"
    for url in HLEYEK_ZIP_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                zip_path.write_bytes(r.read())
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    mname = Path(member).name
                    if mname.lower().endswith((".ttf", ".otf")):
                        (fonts_dir / mname).write_bytes(zf.read(member))
            zip_path.unlink(missing_ok=True)
            break
        except Exception as exc:
            print(f"[synth_printed] Warning: failed downloading HLeyekFont.zip from {url} -> {exc}")
            zip_path.unlink(missing_ok=True)

    return [fonts_dir / n for n in expected if (fonts_dir / n).exists() and (fonts_dir / n).stat().st_size > 10_000]


def ensure_fonts(fonts_dir: Path, extra_fonts_dir: Optional[Path] = None) -> List[Path]:
    fonts_dir.mkdir(parents=True, exist_ok=True)
    font_paths: List[Path] = []
    for fname, url in DEFAULT_FONT_URLS.items():
        fp = fonts_dir / fname
        if not fp.exists() or fp.stat().st_size < 10_000:
            try:
                urllib.request.urlretrieve(url, str(fp))
            except Exception as exc:
                print(f"[synth_printed] Warning: failed downloading {fname} -> {exc}")
                continue
        if fp.exists() and fp.stat().st_size >= 10_000:
            font_paths.append(fp)

    eeyek = _ensure_eeyek_font(fonts_dir)
    if eeyek is not None and eeyek not in font_paths:
        font_paths.append(eeyek)

    for hl_fp in _ensure_hleyek_fonts(fonts_dir):
        if hl_fp not in font_paths:
            font_paths.append(hl_fp)

    if extra_fonts_dir is not None and extra_fonts_dir.exists():
        for ext in ("*.ttf", "*.TTF", "*.otf", "*.OTF"):
            for fp in sorted(extra_fonts_dir.glob(ext)):
                if fp not in font_paths and fp.name.lower() not in {p.name.lower() for p in font_paths}:
                    # Skip EPAOMAYEK.TTF automatically unless a sibling .keymap.json is supplied
                    if fp.stem.lower() == "epaomayek" and not (fp.parent / f"{fp.stem}.keymap.json").exists():
                        continue
                    font_paths.append(fp)
    return font_paths


def _find_latin_fallback_font() -> Optional[Path]:
    for cand in FALLBACK_LATIN_FONTS:
        p = Path(cand)
        if p.exists():
            return p
    return None


def _load_font(font_path: Path, size: int, use_raqm: bool = True) -> ImageFont.FreeTypeFont:
    if use_raqm and features.check("raqm"):
        return ImageFont.truetype(str(font_path), size=size, layout_engine=ImageFont.Layout.RAQM)
    return ImageFont.truetype(str(font_path), size=size)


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


def _cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    n: int = 18,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(n + 1):
        t = i / n
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _draw_thick_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    radius: float,
    fill: int = 255,
) -> None:
    w = max(1, int(round(radius * 2)))
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        draw.line([(x0, y0), (x1, y1)], fill=fill, width=w)
    r = radius * 0.94
    for x, y in pts:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def _draw_til_allograph_b(
    mask_arr: np.ndarray,
    x0: float,
    baseline_y: float,
    cap_h: float,
    adv_w: float,
    rng: random.Random,
) -> None:
    """Composite a 4x supersampled full-cap-height calligraphic Til (`ꯇ`) allograph onto `mask_arr`.

    Real Manipuri newspaper print (Hueiyen Lanpao / Sangai Express) draws `ꯇ` at full cap height
    with a sweeping bottom-left J-hook and a tall downward-curving right arch/teardrop, unlike the
    shorter floating closed-circle `ꯇ` in Noto/Eeyek/RATHA99 TTFs.
    """
    ss = 4
    w = max(8, int(round(adv_w)))
    h = max(12, int(round(cap_h * 1.24)))
    pad = max(4, int(round(cap_h * 0.16)))
    cw, ch = (w + 2 * pad) * ss, (h + 2 * pad) * ss
    tmp = Image.new("L", (cw, ch), 0)
    d = ImageDraw.Draw(tmp)

    ox = pad * ss
    eff_cap_h = cap_h * rng.uniform(0.90, 1.04)
    top_y = (pad + h - eff_cap_h) * ss
    gw = w * ss * rng.uniform(0.90, 1.04)
    gh = eff_cap_h * ss

    stroke_r = max(1.8, eff_cap_h * rng.uniform(0.088, 0.138) * ss * 0.5)
    hook_drop = rng.uniform(0.46, 0.78)
    hook_in = rng.uniform(0.45, 0.66)
    left_tail = rng.uniform(0.08, 0.18)
    top_arch_y = rng.uniform(0.05, 0.13)

    def _p(u: float, v: float) -> Tuple[float, float]:
        return (ox + u * gw, top_y + v * gh)

    # 1. Tall left J/S stem reaching full baseline
    stem1 = _cubic_bezier(_p(left_tail, 0.82), _p(left_tail + 0.02, 1.00), _p(0.36, 0.98), _p(0.40, 0.66), 16)
    stem2 = _cubic_bezier(_p(0.40, 0.66), _p(0.44, 0.38), _p(0.28, 0.20), _p(0.36, top_arch_y + 0.04), 16)
    _draw_thick_polyline(d, stem1 + stem2[1:], stroke_r)

    if rng.random() < 0.82:
        kx, ky = _p(left_tail + 0.01, 0.80)
        kr = stroke_r * rng.uniform(1.10, 1.38)
        d.ellipse((kx - kr, ky - kr, kx + kr, ky + kr), fill=255)

    # 2. Tall top-right arch curving over and dropping down into an open/teardrop right hook
    arch1 = _cubic_bezier(
        _p(0.36, top_arch_y + 0.04),
        _p(0.48, top_arch_y - 0.06),
        _p(0.91, top_arch_y + 0.02),
        _p(0.87, hook_drop * 0.70),
        18,
    )
    arch2 = _cubic_bezier(
        _p(0.87, hook_drop * 0.70),
        _p(0.85, hook_drop + 0.10),
        _p(hook_in + 0.12, hook_drop + 0.08),
        _p(hook_in, hook_drop - rng.uniform(0.06, 0.18)),
        16,
    )
    _draw_thick_polyline(d, arch1 + arch2[1:], stroke_r * 0.96)

    glyph = tmp.resize((w + 2 * pad, h + 2 * pad), Image.Resampling.LANCZOS)
    arr_src = np.asarray(glyph, dtype=np.uint8)
    px = int(round(x0)) - pad
    py = int(round(baseline_y - cap_h)) - (pad + (h - int(round(cap_h))))
    dst_h, dst_w = mask_arr.shape
    src_h, src_w = arr_src.shape
    x1_d, y1_d = max(0, px), max(0, py)
    x2_d, y2_d = min(dst_w, px + src_w), min(dst_h, py + src_h)
    if x2_d > x1_d and y2_d > y1_d:
        sx1, sy1 = x1_d - px, y1_d - py
        sx2, sy2 = sx1 + (x2_d - x1_d), sy1 + (y2_d - y1_d)
        mask_arr[y1_d:y2_d, x1_d:x2_d] = np.maximum(
            mask_arr[y1_d:y2_d, x1_d:x2_d], arr_src[sy1:sy2, sx1:sx2]
        )


def _render_text_ink_mask(
    runs: List[Tuple[str, bool]],
    mtei_font: ImageFont.FreeTypeFont,
    latin_font: Optional[ImageFont.FreeTypeFont],
    pad_x: int,
    pad_top: int,
    pad_bot: int,
    til_allograph_b: bool = False,
    til_legacy_char: str = "f",
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Render mixed runs into a clean uint8 ink alpha mask (0=bg, 255=ink) aligned on one baseline."""
    dummy = Image.new("L", (32, 32), 0)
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

    mask_img = Image.new("L", (cw, ch), 0)
    draw = ImageDraw.Draw(mask_img)

    # Measure reference cap height & Til advance width if substituting calligraphic Allograph B
    til_positions: List[Tuple[float, float]] = []
    cap_h = 0.0
    f_adv = 0.0
    if til_allograph_b:
        ref_bb = dd.textbbox((0, 0), "sKa_", font=mtei_font, anchor="ls")
        cap_h = max(12.0, float(-ref_bb[1]))
        f_adv = max(8.0, float(dd.textlength(til_legacy_char, font=mtei_font)))

    cursor_x = float(pad_x)
    for (seg, is_mtei), adv in zip(runs, seg_advances):
        fnt = mtei_font if (is_mtei or latin_font is None) else latin_font
        if til_allograph_b and is_mtei and til_legacy_char in seg:
            local_x = cursor_x
            parts = seg.split(til_legacy_char)
            for p_idx, part in enumerate(parts):
                if part:
                    draw.text((local_x, baseline_y), part, font=fnt, fill=255, anchor="ls")
                    local_x += float(dd.textlength(part, font=fnt))
                if p_idx < len(parts) - 1:
                    til_positions.append((local_x, f_adv))
                    local_x += f_adv
        else:
            draw.text((cursor_x, baseline_y), seg, font=fnt, fill=255, anchor="ls")
        cursor_x += adv

    arr = np.array(mask_img, dtype=np.uint8)
    if til_positions:
        r_obj = rng if rng is not None else random.Random(42)
        for tx, tadv in til_positions:
            _draw_til_allograph_b(arr, tx, float(baseline_y), cap_h, tadv, r_obj)
    return arr


# ---------------------------------------------------------------------------
# Universal Shape Generalization (Applied to Ink Mask BEFORE Compositing)
# ---------------------------------------------------------------------------

def _apply_morph_stroke_weight(
    mask: np.ndarray,
    rng: random.Random,
    prob: float = 0.55,
    allow_heavy_dilate: bool = True,
) -> np.ndarray:
    """Randomly erode (hairline newsprint) or dilate (heavy display/ink-bleed) glyph strokes.

    Strictly caps erosion at 2x2 so tiny 2px Cheitap dots (Unap ꯨ, Nung ꯪ) and punctuation (`,`, `.`, `:`)
    are never wiped out on 32-44px renders, and caps dilation to 2x2 on small newsprint font sizes so
    narrow glyph loops (e.g. Til ꯇ vs Khou ꯈ) and tight `ꯇꯜ` gaps are not welded into solid blobs.
    """
    if rng.random() >= prob:
        return mask
    if rng.random() < 0.30:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        out = cv2.erode(mask, kernel, iterations=1)
        # Guard against erasing ultra-thin strokes completely
        if int((out > 40).sum()) < max(16, int((mask > 40).sum() * 0.35)):
            return mask
        return out
    k = rng.choice([2, 3]) if allow_heavy_dilate else 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel, iterations=1)


def _apply_aspect_stretch(
    mask: np.ndarray,
    rng: random.Random,
    x_range: Tuple[float, float] = (0.65, 1.35),
    y_range: Tuple[float, float] = (0.88, 1.12),
) -> np.ndarray:
    h, w = mask.shape[:2]
    sx = rng.uniform(*x_range)
    sy = rng.uniform(*y_range)
    nw = max(12, int(round(w * sx)))
    nh = max(12, int(round(h * sy)))
    interp = cv2.INTER_AREA if (sx < 1.0 or sy < 1.0) else cv2.INTER_CUBIC
    return cv2.resize(mask, (nw, nh), interpolation=interp)


def _apply_italic_shear(mask: np.ndarray, rng: random.Random, max_deg: float = 15.0, prob: float = 0.45) -> np.ndarray:
    if rng.random() >= prob:
        return mask
    angle_deg = rng.uniform(-max_deg, max_deg)
    if abs(angle_deg) < 1.5:
        return mask
    shear = math.tan(math.radians(angle_deg))
    h, w = mask.shape[:2]
    extra_x = int(math.ceil(abs(shear) * h)) + 2
    shift_x = extra_x if shear < 0 else 0
    mat = np.float32([[1.0, shear, shift_x], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(mask, mat, (w + extra_x, h), flags=cv2.INTER_LINEAR, borderValue=0)


def _apply_elastic_stroke_warp(
    mask: np.ndarray,
    rng: random.Random,
    alpha_range: Tuple[float, float] = (1.0, 2.4),
    sigma_range: Tuple[float, float] = (7.0, 14.0),
    prob: float = 0.55,
) -> np.ndarray:
    """Smooth low-frequency 2D displacement warp forcing invariance to unseen serif/calligraphic curves."""
    if rng.random() >= prob:
        return mask
    h, w = mask.shape[:2]
    # Generate coarse random field (fast) and upsample smoothly -> equivalent to Gaussian TPS warp
    cell = max(6, int(round(rng.uniform(*sigma_range))))
    gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
    alpha = rng.uniform(*alpha_range)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    dx_small = np_rng.uniform(-alpha, alpha, (gh, gw)).astype(np.float32)
    dy_small = np_rng.uniform(-alpha * 0.75, alpha * 0.75, (gh, gw)).astype(np.float32)
    dx = cv2.resize(dx_small, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(dy_small, (w, h), interpolation=cv2.INTER_CUBIC)
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(mask, grid_x + dx, grid_y + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def apply_shape_generalization(
    mask: np.ndarray,
    rng: random.Random,
    profile: str,
    allow_heavy_dilate: bool = True,
) -> np.ndarray:
    """Apply font-invariance shape transforms tuned to the target domain profile."""
    if profile == "clean_print":
        # Light stretch only so clean Noto/Eeyek baseline remains crisp
        if rng.random() < 0.25:
            mask = _apply_aspect_stretch(mask, rng, x_range=(0.90, 1.10), y_range=(0.95, 1.05))
        return mask

    if profile == "newsprint":
        mask = _apply_morph_stroke_weight(mask, rng, prob=0.70, allow_heavy_dilate=allow_heavy_dilate)
        # Cover both condensed newsprint columns (0.68..0.95) and true unstretched camera aspect (0.95..1.04)
        mask = _apply_aspect_stretch(mask, rng, x_range=(0.68, 1.04), y_range=(0.90, 1.12))
        mask = _apply_italic_shear(mask, rng, max_deg=12.0, prob=0.40)
        mask = _apply_elastic_stroke_warp(mask, rng, alpha_range=(1.0, 2.3), prob=0.65)
        return mask

    if profile == "mv_subtitle":
        mask = _apply_morph_stroke_weight(mask, rng, prob=0.55, allow_heavy_dilate=allow_heavy_dilate)
        mask = _apply_aspect_stretch(mask, rng, x_range=(0.82, 1.35), y_range=(0.88, 1.15))
        mask = _apply_italic_shear(mask, rng, max_deg=15.0, prob=0.55)
        mask = _apply_elastic_stroke_warp(mask, rng, alpha_range=(0.9, 2.2), prob=0.55)
        return mask

    # textbook_photo & signboard_wild
    mask = _apply_morph_stroke_weight(mask, rng, prob=0.45, allow_heavy_dilate=allow_heavy_dilate)
    mask = _apply_aspect_stretch(mask, rng, x_range=(0.75, 1.25), y_range=(0.90, 1.10))
    mask = _apply_italic_shear(mask, rng, max_deg=10.0, prob=0.35)
    mask = _apply_elastic_stroke_warp(mask, rng, alpha_range=(0.8, 1.8), prob=0.45)
    return mask


# ---------------------------------------------------------------------------
# Camera, Newsprint & Music-Video Compositing Helpers
# ---------------------------------------------------------------------------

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
    return np.clip(img.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)


def _apply_jpeg_compression(pil_img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _make_busy_video_background(
    h: int,
    w: int,
    rng: random.Random,
    bg_images: Optional[Sequence[Path]] = None,
) -> np.ndarray:
    """Produce a realistic busy photo/music-video frame background crop."""
    if bg_images and rng.random() < 0.70:
        try:
            src = Image.open(rng.choice(bg_images)).convert("RGB")
            sw, sh = src.size
            if sw >= 32 and sh >= 32:
                crop_h = min(sh, max(h, int(sh * rng.uniform(0.12, 0.45))))
                crop_w = min(sw, max(w, int(crop_h * (w / max(h, 1)))))
                x0 = rng.randint(0, max(0, sw - crop_w))
                y0 = rng.randint(0, max(0, sh - crop_h))
                crop = src.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((w, h), Image.Resampling.BILINEAR)
                return np.array(crop, dtype=np.uint8)
        except Exception:
            pass

    # Rich procedural music-video scene: multi-color gradient + stage/foliage shapes + bokeh
    c1 = np.array([rng.randint(10, 210), rng.randint(10, 210), rng.randint(10, 220)], dtype=np.float32)
    c2 = np.array([rng.randint(10, 220), rng.randint(10, 220), rng.randint(10, 220)], dtype=np.float32)
    if rng.random() < 0.5:
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        bg = c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t
        bg = np.repeat(bg, h, axis=0)
    else:
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        bg = c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t
        bg = np.repeat(bg, w, axis=1)
    bg = np.clip(bg, 0, 255).astype(np.uint8)

    # Add bokeh circles, light streaks, and high-contrast scene clutter
    overlay = bg.copy()
    for _ in range(rng.randint(5, 16)):
        col = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        if rng.random() < 0.65:
            cx, cy = rng.randint(0, w), rng.randint(0, h)
            rad = rng.randint(max(4, h // 8), max(8, h // 2))
            cv2.circle(overlay, (cx, cy), rad, col, -1)
        else:
            p1 = (rng.randint(0, w), rng.randint(0, h))
            p2 = (rng.randint(0, w), rng.randint(0, h))
            cv2.line(overlay, p1, p2, col, thickness=rng.randint(2, max(3, h // 6)))
    if rng.random() < 0.7:
        overlay = cv2.GaussianBlur(overlay, (0, 0), sigmaX=rng.uniform(1.5, 6.0))
    alpha = rng.uniform(0.35, 0.75)
    bg = cv2.addWeighted(bg, 1.0 - alpha, overlay, alpha, 0)

    # Optional semi-transparent dark cinematic subtitle bar
    if rng.random() < 0.30:
        bar_alpha = rng.uniform(0.25, 0.55)
        bg = (bg.astype(np.float32) * (1.0 - bar_alpha)).astype(np.uint8)
    return bg


def _composite_mv_subtitle(
    ink_mask: np.ndarray,
    rng: random.Random,
    bg_images: Optional[Sequence[Path]] = None,
) -> np.ndarray:
    """Composite ink mask as Manipuri music-video subtitle: thick outline + drop shadow + neon/gradient fill."""
    h, w = ink_mask.shape[:2]
    bg = _make_busy_video_background(h, w, rng, bg_images=bg_images).astype(np.float32)

    # 1. Drop shadow / outer neon glow
    if rng.random() < 0.80:
        dx = rng.randint(-4, 5)
        dy = rng.randint(1, 5)
        mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        shadow = cv2.warpAffine(ink_mask, mat, (w, h), borderValue=0)
        glow_k = rng.choice([3, 5, 7])
        shadow = cv2.dilate(shadow, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (glow_k, glow_k)), iterations=1)
        if rng.random() < 0.75:
            shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=rng.uniform(1.2, 3.8))
        sh_alpha = (shadow.astype(np.float32) / 255.0) * rng.uniform(0.45, 0.90)
        # Mostly dark shadow, sometimes bright neon glow
        if rng.random() < 0.80:
            sh_col = np.array([rng.randint(0, 25), rng.randint(0, 25), rng.randint(0, 35)], dtype=np.float32)
        else:
            sh_col = np.array(
                rng.choice([(255, 40, 180), (0, 230, 255), (255, 210, 0), (80, 255, 120)]),
                dtype=np.float32,
            )
        bg = bg * (1.0 - sh_alpha[:, :, None]) + sh_col[None, None, :] * sh_alpha[:, :, None]

    # 2. Thick contrasting stroke outline (2-5 px)
    stroke_px = rng.randint(2, 5)
    ksize = 2 * stroke_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    outer = cv2.dilate(ink_mask, kernel, iterations=1)
    # Soften outline edge slightly so it looks anti-aliased like video rendering
    outer = cv2.GaussianBlur(outer, (3, 3), 0.6)
    out_alpha = outer.astype(np.float32) / 255.0

    # Pick high-contrast (fill, outline) pair
    style_pairs = [
        ((252, 252, 252), (12, 12, 16)),    # Crisp white + black outline
        ((255, 230, 50), (16, 12, 10)),     # Bright yellow + black outline
        ((255, 255, 255), (15, 45, 130)),   # White + royal blue outline
        ((255, 248, 220), (140, 18, 22)),   # Cream + crimson outline
        ((70, 245, 255), (10, 22, 48)),     # Neon cyan + dark navy outline
        ((255, 115, 210), (24, 10, 32)),    # Pink/magenta + deep purple outline
        ((255, 70, 60), (248, 248, 248)),   # Red + white outline
        ((22, 24, 30), (245, 245, 245)),    # Black + thick white sticker outline
    ]
    fg_rgb, out_rgb = rng.choice(style_pairs)
    out_col = np.array(out_rgb, dtype=np.float32)
    bg = bg * (1.0 - out_alpha[:, :, None]) + out_col[None, None, :] * out_alpha[:, :, None]

    # 3. Solid OR vertical/horizontal gradient foreground fill
    fg_alpha = ink_mask.astype(np.float32) / 255.0
    if rng.random() < 0.35:
        fg2 = rng.choice([(255, 215, 40), (255, 130, 50), (120, 240, 255), (255, 255, 255), (255, 95, 175)])
        c_top = np.array(fg_rgb, dtype=np.float32)
        c_bot = np.array(fg2, dtype=np.float32)
        grad_y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        fg_layer = c_top[None, None, :] * (1.0 - grad_y) + c_bot[None, None, :] * grad_y
    else:
        fg_layer = np.array(fg_rgb, dtype=np.float32)[None, None, :]

    comp = bg * (1.0 - fg_alpha[:, :, None]) + fg_layer * fg_alpha[:, :, None]
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.normal(0.0, rng.uniform(2.5, 7.5), comp.shape).astype(np.float32)
    return np.clip(comp + noise, 0, 255).astype(np.uint8)


def _composite_newsprint(ink_mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Composite ink mask as Manipuri newspaper clipping (Poknapham/Sangai Express/Hueiyen Lanpao)."""
    h, w = ink_mask.shape[:2]
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    # Grayscale or warm aged sepia newsprint paper
    base_lum = rng.randint(188, 236)
    if rng.random() < 0.55:
        paper_rgb = np.array(
            [base_lum, max(165, base_lum - rng.randint(2, 10)), max(150, base_lum - rng.randint(8, 26))],
            dtype=np.float32,
        )
    else:
        paper_rgb = np.array([base_lum, base_lum, base_lum], dtype=np.float32)

    canvas = np.broadcast_to(paper_rgb[None, None, :], (h, w, 3)).copy()

    # Fine newsprint paper fiber / halftone grain
    grain = np_rng.normal(0.0, rng.uniform(4.5, 11.0), (h, w, 1)).astype(np.float32)
    canvas += grain

    # Subtle reverse-page bleed-through (mirrored faint text ghosting through thin newsprint)
    if rng.random() < 0.65:
        ghost = ink_mask[:, ::-1]
        shift_x = rng.randint(-12, 12)
        shift_y = rng.randint(-6, 6)
        mat = np.float32([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]])
        ghost = cv2.warpAffine(ghost, mat, (w, h), borderValue=0)
        ghost = cv2.GaussianBlur(ghost, (3, 3), 0.9)
        g_alpha = (ghost.astype(np.float32) / 255.0) * rng.uniform(0.04, 0.13)
        canvas = canvas * (1.0 - g_alpha[:, :, None]) + 40.0 * g_alpha[:, :, None]

    # Ink with halftone speckle / uneven ink absorption
    ink_val = rng.randint(18, 72)
    ink_col = np.array([ink_val, ink_val + rng.randint(0, 8), ink_val + rng.randint(0, 12)], dtype=np.float32)
    ink_f = ink_mask.astype(np.float32) / 255.0
    if rng.random() < 0.65:
        speckle = np_rng.uniform(0.72, 1.05, (h, w)).astype(np.float32)
        ink_f = np.clip(ink_f * speckle, 0.0, 1.0)
    canvas = canvas * (1.0 - ink_f[:, :, None]) + ink_col[None, None, :] * ink_f[:, :, None]
    arr = np.clip(canvas, 0, 255).astype(np.uint8)

    # Occasional adjacent-line stroke peek at very top/bottom border (simulates tightly stacked newsprint lines)
    if rng.random() < 0.35 and h >= 28:
        peek_col = (int(ink_val + 10), int(ink_val + 10), int(ink_val + 12))
        if rng.random() < 0.65:
            # Top border peek (bottom tips of previous line's Unap/Apun)
            peek_h = rng.randint(2, min(5, h // 10))
            for _ in range(rng.randint(2, 6)):
                px0 = rng.randint(0, max(0, w - 18))
                px1 = min(w - 1, px0 + rng.randint(6, 28))
                cv2.rectangle(arr, (px0, 0), (px1, peek_h), peek_col, -1)
        if rng.random() < 0.65:
            # Bottom border peek (top tips of next line's Nung/Onap)
            peek_h = rng.randint(2, min(5, h // 10))
            for _ in range(rng.randint(2, 6)):
                px0 = rng.randint(0, max(0, w - 18))
                px1 = min(w - 1, px0 + rng.randint(5, 22))
                cv2.rectangle(arr, (px0, h - peek_h), (px1, h - 1), peek_col, -1)

    # Occasional newspaper column divider / rule line near margin
    if rng.random() < 0.35:
        rule_col = (int(ink_val + 25), int(ink_val + 25), int(ink_val + 25))
        thick = rng.choice([1, 2])
        edge = rng.choice(["top", "bottom", "left", "right"])
        if edge == "top":
            y = rng.randint(1, max(2, min(6, h // 8)))
            cv2.line(arr, (0, y), (w - 1, y), rule_col, thick)
        elif edge == "bottom":
            y = h - rng.randint(2, max(3, min(7, h // 8)))
            cv2.line(arr, (0, y), (w - 1, y), rule_col, thick)
        elif edge == "left":
            x = rng.randint(1, max(2, min(8, w // 12)))
            cv2.line(arr, (x, 0), (x, h - 1), rule_col, thick)
        else:
            x = w - rng.randint(2, max(3, min(9, w // 12)))
            cv2.line(arr, (x, 0), (x, h - 1), rule_col, thick)

    if rng.random() < 0.65:
        arr = _apply_perspective_tilt(arr, rng, max_frac=rng.uniform(0.015, 0.06))
    if rng.random() < 0.80:
        arr = _apply_lighting_gradient(arr, rng, strength=rng.uniform(0.14, 0.34))
    # Simulate low-DPI newspaper print / phone zoom softness
    if rng.random() < 0.55:
        low_s = rng.uniform(0.55, 0.85)
        lw, lh = max(16, int(w * low_s)), max(16, int(h * low_s))
        arr = cv2.resize(cv2.resize(arr, (lw, lh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    return arr


def compose_styled_line(
    ink_mask: np.ndarray,
    rng: random.Random,
    profile: str = "textbook_photo",
    target_height: int = 64,
    max_width: int = 768,
    bg_images: Optional[Sequence[Path]] = None,
    domain_override: Optional[int] = None,
    allow_heavy_dilate: bool = True,
) -> Tuple[Image.Image, int]:
    """Turn any uint8 ink mask (0=bg, 255=ink) into a realistic target-height RGB OCR line.

    Shared by both font-based `render_synthetic_line` and 1-shot `glyph_bank_synth.py`.
    """
    domain_id = domain_override if domain_override is not None else PROFILE_TO_DOMAIN.get(profile, DOMAIN_TEXTBOOK)

    # 1. Universal shape generalization on ink mask before compositing
    warped_mask = apply_shape_generalization(
        ink_mask, rng, profile=profile, allow_heavy_dilate=allow_heavy_dilate
    )

    # 2. Domain-specific compositing
    if profile == "mv_subtitle":
        arr = _composite_mv_subtitle(warped_mask, rng, bg_images=bg_images)
    elif profile == "newsprint":
        arr = _composite_newsprint(warped_mask, rng)
    else:
        if profile == "clean_print":
            if rng.random() < 0.22:
                # Crisp dark-mode UI (light text on pure black / Material #121212)
                bg_val = rng.randint(0, 28)
                bg_rgb = (bg_val, bg_val, bg_val)
                fg_val = rng.randint(220, 255)
                fg_rgb = (fg_val, fg_val, fg_val)
            else:
                bg_val = rng.randint(242, 255)
                bg_rgb = (bg_val, bg_val, bg_val)
                fg_val = rng.randint(10, 45)
                fg_rgb = (fg_val, fg_val, fg_val)
        elif profile == "textbook_photo":
            base = rng.randint(215, 248)
            bg_rgb = (
                min(255, base + rng.randint(-5, 8)),
                min(255, base + rng.randint(-8, 4)),
                max(180, base - rng.randint(2, 24)),
            )
            fg_v = rng.randint(15, 70)
            fg_rgb = (fg_v + rng.randint(0, 12), fg_v + rng.randint(0, 10), fg_v + rng.randint(0, 15))
        else:  # signboard_wild
            palettes = [
                ((18, 62, 130), (245, 248, 252)),
                ((242, 205, 42), (22, 24, 28)),
                ((22, 102, 58), (245, 248, 245)),
                ((165, 28, 32), (250, 248, 245)),
                ((242, 244, 248), (18, 42, 115)),
                ((30, 34, 42), (240, 215, 70)),
            ]
            bg_rgb, fg_rgb = rng.choice(palettes)
            bg_rgb = tuple(int(np.clip(c + rng.randint(-15, 15), 0, 255)) for c in bg_rgb)
            fg_rgb = tuple(int(np.clip(c + rng.randint(-15, 15), 0, 255)) for c in fg_rgb)

        alpha = warped_mask.astype(np.float32)[:, :, None] / 255.0
        bg_c = np.array(bg_rgb, dtype=np.float32)[None, None, :]
        fg_c = np.array(fg_rgb, dtype=np.float32)[None, None, :]
        arr = np.clip(bg_c * (1.0 - alpha) + fg_c * alpha, 0, 255).astype(np.uint8)

        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        if profile == "textbook_photo":
            if rng.random() < 0.60:
                arr = _apply_perspective_tilt(arr, rng, max_frac=rng.uniform(0.02, 0.07))
            noise = np_rng.normal(0.0, rng.uniform(2.0, 6.5), arr.shape).astype(np.float32)
            arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if rng.random() < 0.75:
                arr = _apply_lighting_gradient(arr, rng, strength=rng.uniform(0.12, 0.28))
        elif profile == "signboard_wild":
            if rng.random() < 0.80:
                arr = _apply_perspective_tilt(arr, rng, max_frac=rng.uniform(0.03, 0.11))
            noise = np_rng.normal(0.0, rng.uniform(4.0, 10.0), arr.shape).astype(np.float32)
            arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if rng.random() < 0.85:
                arr = _apply_lighting_gradient(arr, rng, strength=rng.uniform(0.18, 0.35))

    pil_img = Image.fromarray(arr)

    # 3. Aspect-preserving resize to target_height=64 (clamped to max_width=768)
    scale = target_height / max(pil_img.height, 1)
    new_w = max(24, min(max_width, int(round(pil_img.width * scale))))
    pil_img = pil_img.resize((new_w, target_height), resample=Image.Resampling.BICUBIC)

    # 4. Optical blur & codec compression
    if profile == "mv_subtitle":
        if rng.random() < 0.35:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.90)))
        if rng.random() < 0.85:
            pil_img = _apply_jpeg_compression(pil_img, quality=rng.randint(28, 70))
    elif profile == "newsprint":
        if rng.random() < 0.45:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.30, 0.95)))
        if rng.random() < 0.80:
            pil_img = _apply_jpeg_compression(pil_img, quality=rng.randint(38, 80))
    elif profile != "clean_print":
        if rng.random() < 0.35:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.85)))
        if rng.random() < 0.65:
            pil_img = _apply_jpeg_compression(pil_img, quality=rng.randint(45, 88))

    return pil_img, domain_id


def render_synthetic_line(
    text: str,
    font_cache: Dict[Tuple[str, int, bool], ImageFont.FreeTypeFont],
    font_paths: Sequence[Path],
    rng: random.Random,
    profile: str = "textbook_photo",
    target_height: int = 64,
    max_width: int = 768,
    font_specs: Optional[Sequence[FontSpec]] = None,
    bg_images: Optional[Sequence[Path]] = None,
    force_til_allograph_b: Optional[bool] = None,
) -> Tuple[Image.Image, int]:
    """Render one Meetei Mayek line across Unicode or legacy fonts with realistic domain styling."""
    specs = list(font_specs) if font_specs is not None else build_font_specs(font_paths)
    has_apun_unap = "\uabed" in text and "\uabe8" in text
    has_til_confusable = ("\uabc7\uabdc" in text) or (
        "\uabc7" in text and ("\uabc8" in text or "\uabcb" in text)
    )
    # Give Noto Sans Meetei Mayek 55% weight on Apun+Unap lines so all 8 Noto weights learn the tight glyph collision
    if has_apun_unap and rng.random() < 0.55:
        noto_specs = [s for s in specs if s.family == "NotoSansMeeteiMayek"]
        spec = rng.choice(noto_specs) if noto_specs else sample_balanced_font(specs, rng)
    # Give condensed legacy fonts (RATHA_Newspaper / Rathayek_MV) 55% weight on Til/Til+LaiL confusable drills
    elif has_til_confusable and rng.random() < 0.55:
        ratha_specs = [s for s in specs if s.family in ("RATHA_Newspaper", "Rathayek_MV")]
        spec = sample_balanced_font(ratha_specs, rng) if ratha_specs else sample_balanced_font(specs, rng)
    else:
        spec = sample_balanced_font(specs, rng)

    use_raqm = True
    runs: List[Tuple[str, bool]]
    if spec.keymap is not None:
        leg_runs = spec.keymap.split_legacy_runs(text)
        if leg_runs is not None:
            runs = leg_runs
            use_raqm = False
        else:
            # Fallback to a Unicode font if this line contains unmapped Meetei codepoints
            unicode_specs = [s for s in specs if s.keymap is None]
            if unicode_specs:
                spec = sample_balanced_font(unicode_specs, rng)
            runs = _split_script_runs(text)
    else:
        runs = _split_script_runs(text)

    font_size = rng.choice([28, 32, 36, 40, 44, 48])
    key = (str(spec.path), font_size, use_raqm)
    if key not in font_cache:
        font_cache[key] = _load_font(spec.path, font_size, use_raqm=use_raqm)
    font = font_cache[key]

    latin_font: Optional[ImageFont.FreeTypeFont] = None
    needs_latin = any(not is_mtei for _, is_mtei in runs)
    if use_raqm or needs_latin:
        latin_path = _find_latin_fallback_font()
        if latin_path is not None:
            lkey = (str(latin_path), font_size, True)
            if lkey not in font_cache:
                font_cache[lkey] = _load_font(latin_path, font_size, use_raqm=True)
            latin_font = font_cache[lkey]

    pad_x = rng.randint(12, 22)
    if profile == "newsprint" and rng.random() < 0.40:
        # Tight vertical crops matching real densely stacked Hueiyen Lanpao newsprint lines
        pad_top = rng.randint(4, 12)
        pad_bot = rng.randint(4, 12)
    elif profile == "newsprint":
        # Realistic DBNet headroom crops (`pad_top=0.24*h`, `pad_bot=0.28*h` -> ~32-42px effective glyph height in H=64)
        pad_top = rng.randint(10, 22)
        pad_bot = rng.randint(10, 24)
    else:
        pad_top = rng.randint(12, 24)
        pad_bot = rng.randint(12, 22)
    use_til_b = False
    til_leg_ch = "f"
    if spec.keymap is not None and not use_raqm and "\uabc7" in text:
        til_leg_ch = spec.keymap.unicode_to_legacy.get("\uabc7", "f")
        if force_til_allograph_b is not None:
            use_til_b = bool(force_til_allograph_b)
        else:
            # 55% Hueiyen Lanpao calligraphic Allograph B / 45% standard RATHA99 Allograph A
            use_til_b = rng.random() < 0.55

    ink_mask = _render_text_ink_mask(
        runs=runs,
        mtei_font=font,
        latin_font=latin_font,
        pad_x=pad_x,
        pad_top=pad_top,
        pad_bot=pad_bot,
        til_allograph_b=use_til_b,
        til_legacy_char=til_leg_ch,
        rng=rng,
    )

    return compose_styled_line(
        ink_mask=ink_mask,
        rng=rng,
        profile=profile,
        target_height=target_height,
        max_width=max_width,
        bg_images=bg_images,
        allow_heavy_dilate=not (profile == "newsprint" and font_size <= 32),
    )


def _discover_bg_images(bg_images_dir: Optional[Path]) -> List[Path]:
    if bg_images_dir is None or not bg_images_dir.exists():
        return []
    imgs: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        imgs.extend(sorted(bg_images_dir.glob(ext)))
    return imgs


def generate_dataset_split(
    lines_file: Path,
    out_dir: Path,
    font_paths: Sequence[Path],
    profile_weights: Sequence[float] = DEFAULT_PROFILE_WEIGHTS,
    target_height: int = 64,
    max_width: int = 768,
    seed: int = 42,
    save_qa_sheet: bool = False,
    bg_images_dir: Optional[Path] = None,
) -> Path:
    rng = random.Random(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    lines = [ln.strip() for ln in lines_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    profiles = list(PROFILE_NAMES[: len(profile_weights)])
    font_specs = build_font_specs(font_paths)
    bg_images = _discover_bg_images(bg_images_dir)
    font_cache: Dict[Tuple[str, int, bool], ImageFont.FreeTypeFont] = {}

    manifest_path = out_dir / "manifest.jsonl"
    qa_by_profile: Dict[str, List[Image.Image]] = {p: [] for p in profiles}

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
                font_specs=font_specs,
                bg_images=bg_images,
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
            if save_qa_sheet and len(qa_by_profile[profile]) < 6:
                qa_by_profile[profile].append(img.copy())

    if save_qa_sheet:
        qa_rows: List[Tuple[str, Image.Image]] = []
        for p in profiles:
            for im in qa_by_profile[p]:
                qa_rows.append((p, im))
        if qa_rows:
            sheet_w = max_width + 140
            row_h = target_height + 14
            sheet = Image.new("RGB", (sheet_w, row_h * len(qa_rows) + 16), (242, 244, 248))
            draw = ImageDraw.Draw(sheet)
            for i, (prof, im) in enumerate(qa_rows):
                y = 8 + i * row_h
                draw.text((10, y + target_height // 3), prof, fill=(40, 44, 52))
                sheet.paste(im, (128, y))
            sheet.save(out_dir / "qa_contact_sheet.png")

    families = sorted({s.family for s in font_specs})
    legacy_cnt = sum(1 for s in font_specs if s.keymap is not None)
    print(
        f"[synth_printed] Rendered {len(lines)} lines -> {manifest_path} "
        f"(raqm={features.check('raqm')}, families={families}, legacy_fonts={legacy_cnt}, bg_imgs={len(bg_images)})"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-font/newspaper/MV synthetic Meetei Mayek dataset.")
    parser.add_argument("--train-lines", type=Path, required=True)
    parser.add_argument("--val-lines", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fonts-dir", type=Path, required=True)
    parser.add_argument("--extra-fonts-dir", type=Path, default=None)
    parser.add_argument("--bg-images-dir", type=Path, default=None)
    args = parser.parse_args()

    if not features.check("raqm"):
        print("[synth_printed] WARNING: Pillow libraqm (HarfBuzz) is NOT active! Install libraqm-dev for accurate shaping.")

    fonts = ensure_fonts(args.fonts_dir, args.extra_fonts_dir)
    if not fonts:
        raise RuntimeError(f"No Meetei Mayek fonts available in {args.fonts_dir} or {args.extra_fonts_dir}")
    generate_dataset_split(
        args.train_lines,
        args.out_dir / "train",
        fonts,
        seed=42,
        save_qa_sheet=True,
        bg_images_dir=args.bg_images_dir,
    )
    generate_dataset_split(
        args.val_lines,
        args.out_dir / "val",
        fonts,
        seed=10042,
        save_qa_sheet=False,
        bg_images_dir=args.bg_images_dir,
    )


if __name__ == "__main__":
    main()
