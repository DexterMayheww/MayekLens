"""MayekLens — Week-1 HoD Institutional Approval Live PoC Web App (Colab T4/L4).

Intentional Minimalist, mobile-first & native dark-mode Gradio interface showcasing:
  Tab 1 (Lens): CRAFT script-agnostic line detection -> MayekFormer-2D v2 ->
         IndicTrans2 / Aksharamukha / NLLB fallback -> In-Place AR Translation Overlay.
  Tab 2 (vs. Baselines): Side-by-side MayekFormer-2D v2 vs. EasyOCR & Tesseract.
  Tab 3 (56-Char Sheet): ArUco rectification + coral/B&W guide removal.

Usage on Colab Pro (T4 recommended during pitch to minimize CU burn):
    python demo/hod_poc_app.py --checkpoint /content/drive/MyDrive/MayekLens/checkpoints/week1_poc/best.pt --share
"""

from __future__ import annotations

import argparse
import html
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from demo.overlay_renderer import OverlayBox, render_ar_overlay
from mayek_ocr.data.dataset import pick_width_bucket, preprocess_line_image
from mayek_ocr.data.sheet_to_font import extract_sheet_glyphs
from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.unicode_grammar import MeeteiMayekVocab

HEAD_HTML = """
<meta name="color-scheme" content="light dark" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+Meetei+Mayek:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
"""

CUSTOM_CSS = """
:root {
  color-scheme: light dark;
  --ml-bg: #f7f7f5;
  --ml-surface: #ffffff;
  --ml-surface-2: #f1f2f4;
  --ml-ink: #0f1419;
  --ml-ink-2: #4b5563;
  --ml-muted: #6b7280;
  --ml-border: rgba(15, 20, 25, 0.10);
  --ml-border-strong: rgba(15, 20, 25, 0.18);
  --ml-accent: #0d9488;
  --ml-accent-hover: #0f766e;
  --ml-accent-soft: rgba(13, 148, 136, 0.10);
  --ml-accent-border: rgba(13, 148, 136, 0.28);
  --ml-cta-bg: #111318;
  --ml-cta-fg: #ffffff;
  --ml-shadow: 0 1px 2px rgba(15, 20, 25, 0.04), 0 8px 24px rgba(15, 20, 25, 0.04);

  /* Override Gradio native semantic tokens (eliminates default orange + light clashes) */
  --body-background-fill: var(--ml-bg) !important;
  --body-text-color: var(--ml-ink) !important;
  --body-text-color-subdued: var(--ml-muted) !important;
  --background-fill-primary: var(--ml-surface) !important;
  --background-fill-secondary: var(--ml-surface-2) !important;
  --block-background-fill: var(--ml-surface) !important;
  --block-border-color: var(--ml-border) !important;
  --block-label-text-color: var(--ml-muted) !important;
  --border-color-primary: var(--ml-border) !important;
  --border-color-accent: var(--ml-accent) !important;
  --input-background-fill: var(--ml-surface) !important;
  --input-border-color: var(--ml-border) !important;
  --input-border-color-focus: var(--ml-accent) !important;
  --color-accent: var(--ml-accent) !important;
  --color-accent-soft: var(--ml-accent-soft) !important;
  --link-text-color: var(--ml-accent) !important;
  --checkbox-background-color-selected: var(--ml-accent) !important;
  --checkbox-border-color-selected: var(--ml-accent) !important;
  --checkbox-border-color-focus: var(--ml-accent) !important;
  --button-primary-background-fill: var(--ml-cta-bg) !important;
  --button-primary-background-fill-hover: var(--ml-accent) !important;
  --button-primary-text-color: var(--ml-cta-fg) !important;
  --button-primary-border-color: transparent !important;
  --font: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

@media (prefers-color-scheme: dark) {
  :root {
    --ml-bg: #090b0f;
    --ml-surface: #11151d;
    --ml-surface-2: #171c26;
    --ml-ink: #f3f5f8;
    --ml-ink-2: #cbd5e1;
    --ml-muted: #8b96a8;
    --ml-border: rgba(255, 255, 255, 0.09);
    --ml-border-strong: rgba(255, 255, 255, 0.16);
    --ml-accent: #2dd4bf;
    --ml-accent-hover: #14b8a6;
    --ml-accent-soft: rgba(45, 212, 191, 0.12);
    --ml-accent-border: rgba(45, 212, 191, 0.30);
    --ml-cta-bg: #14b8a6;
    --ml-cta-fg: #041311;
    --ml-shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 12px 32px rgba(0, 0, 0, 0.28);
  }
}

.dark,
body.dark,
.gradio-container.dark {
  --ml-bg: #090b0f;
  --ml-surface: #11151d;
  --ml-surface-2: #171c26;
  --ml-ink: #f3f5f8;
  --ml-ink-2: #cbd5e1;
  --ml-muted: #8b96a8;
  --ml-border: rgba(255, 255, 255, 0.09);
  --ml-border-strong: rgba(255, 255, 255, 0.16);
  --ml-accent: #2dd4bf;
  --ml-accent-hover: #14b8a6;
  --ml-accent-soft: rgba(45, 212, 191, 0.12);
  --ml-accent-border: rgba(45, 212, 191, 0.30);
  --ml-cta-bg: #14b8a6;
  --ml-cta-fg: #041311;
  --ml-shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 12px 32px rgba(0, 0, 0, 0.28);
}

html, body {
  background: var(--ml-bg) !important;
  color: var(--ml-ink) !important;
  font-family: var(--font) !important;
  -webkit-font-smoothing: antialiased;
}

.gradio-container {
  background: var(--ml-bg) !important;
  color: var(--ml-ink) !important;
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 12px 16px 40px 16px !important;
}

/* Remove footer noise for clean institutional showcase */
footer {
  opacity: 0.55;
  font-size: 0.75rem !important;
}

/* Editorial Masthead */
.ml-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 12px 20px;
  padding: 10px 0 18px 0;
  margin-bottom: 18px;
  border-bottom: 1px solid var(--ml-border);
}

.ml-brand {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 220px;
}

.ml-title-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

.ml-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--ml-accent);
  box-shadow: 0 0 0 4px var(--ml-accent-soft);
  flex-shrink: 0;
}

.ml-title {
  font-size: 1.5rem;
  font-weight: 700;
  letter-spacing: -0.035em;
  line-height: 1.1;
  color: var(--ml-ink);
  margin: 0;
}

.ml-sub {
  font-size: 0.84rem;
  color: var(--ml-muted);
  line-height: 1.4;
}

.ml-meta-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.ml-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 500;
  white-space: nowrap;
  padding: 5px 10px;
  border-radius: 8px;
  border: 1px solid var(--ml-border);
  background: var(--ml-surface);
  color: var(--ml-ink-2);
}

.ml-badge--accent {
  color: var(--ml-accent);
  background: var(--ml-accent-soft);
  border-color: var(--ml-accent-border);
}

/* Tabs — compact, mobile-safe, jade indicator (no Gradio orange) */
.tab-nav,
[role="tablist"] {
  border-bottom: 1px solid var(--ml-border) !important;
  gap: 6px !important;
  margin-bottom: 18px !important;
  flex-wrap: nowrap !important;
  overflow-x: auto !important;
}

.tab-nav button,
[role="tab"] {
  font-family: var(--font) !important;
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  color: var(--ml-muted) !important;
  padding: 10px 14px !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  background: transparent !important;
  white-space: nowrap !important;
  transition: color 0.15s ease, border-color 0.15s ease;
}

.tab-nav button:hover,
[role="tab"]:hover {
  color: var(--ml-ink) !important;
}

.tab-nav button.selected,
[role="tab"][aria-selected="true"] {
  color: var(--ml-ink) !important;
  border-bottom: 2px solid var(--ml-accent) !important;
}

/* Eyebrow section headers */
.ml-eyebrow {
  font-family: var(--font-mono);
  font-size: 0.70rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ml-muted);
  margin: 2px 0 6px 2px;
}

/* Surface framing for Gradio blocks */
.ml-panel,
.ml-image-frame {
  border-radius: 14px !important;
  border: 1px solid var(--ml-border) !important;
  background: var(--ml-surface) !important;
  box-shadow: var(--ml-shadow) !important;
  overflow: hidden !important;
}

.ml-image-frame .image-container,
.ml-image-frame img {
  border-radius: 12px !important;
}

/* Override Gradio orange accents inside inputs, radios, checkboxes, upload icons */
.gradio-container svg {
  color: inherit;
}

input[type="radio"]:checked,
input[type="checkbox"]:checked {
  accent-color: var(--ml-accent) !important;
  background-color: var(--ml-accent) !important;
  border-color: var(--ml-accent) !important;
}

/* Primary CTA Button */
button.primary,
button.lg.primary {
  background: var(--ml-cta-bg) !important;
  color: var(--ml-cta-fg) !important;
  border: 1px solid transparent !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  letter-spacing: -0.01em !important;
  padding: 12px 18px !important;
  min-height: 46px !important;
  transition: transform 0.12s ease, background 0.15s ease, box-shadow 0.15s ease !important;
}

button.primary:hover,
button.lg.primary:hover {
  background: var(--ml-accent-hover) !important;
  color: #ffffff !important;
  transform: translateY(-1px);
  box-shadow: 0 6px 18px var(--ml-accent-soft) !important;
}

/* Telemetry Strip */
.ml-telemetry {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 12px 0 14px 0;
}

.ml-stat {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 10px;
  border-radius: 8px;
  background: var(--ml-surface);
  border: 1px solid var(--ml-border);
  font-size: 0.78rem;
  color: var(--ml-muted);
}

.ml-stat strong {
  font-family: var(--font-mono);
  font-weight: 600;
  color: var(--ml-ink);
}

.ml-stat--accent strong {
  color: var(--ml-accent);
}

/* Editorial Passage Summary & Line Cards */
.ml-results-stack {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.ml-passage-card {
  padding: 14px 16px;
  border-radius: 12px;
  background: var(--ml-accent-soft);
  border: 1px solid var(--ml-accent-border);
}

.ml-passage-label {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ml-accent);
  margin-bottom: 6px;
}

.ml-passage-text {
  font-size: 0.96rem;
  line-height: 1.55;
  color: var(--ml-ink);
  font-weight: 500;
}

.ml-line-card {
  padding: 13px 15px;
  border-radius: 12px;
  background: var(--ml-surface);
  border: 1px solid var(--ml-border);
  box-shadow: var(--ml-shadow);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.ml-line-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}

.ml-line-idx {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--ml-muted);
  letter-spacing: 0.04em;
}

.ml-conf-pill {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 600;
  white-space: nowrap;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--ml-accent-soft);
  color: var(--ml-accent);
  border: 1px solid var(--ml-accent-border);
}

.ml-mtei-text {
  font-family: 'Noto Sans Meetei Mayek', var(--font);
  font-size: 1.12rem;
  line-height: 1.65;
  color: var(--ml-ink);
  word-break: break-word;
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--ml-surface-2);
}

.ml-trans-text {
  font-size: 0.94rem;
  line-height: 1.5;
  color: var(--ml-ink-2);
  padding: 0 2px;
}

.ml-empty-state {
  padding: 28px 18px;
  text-align: center;
  border-radius: 12px;
  border: 1px dashed var(--ml-border-strong);
  background: var(--ml-surface);
  color: var(--ml-muted);
  font-size: 0.88rem;
  line-height: 1.5;
}

/* Baseline Comparison Cards (Tab 2) */
.ml-cmp-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.ml-cmp-card {
  padding: 15px 16px;
  border-radius: 12px;
  background: var(--ml-surface);
  border: 1px solid var(--ml-border);
  box-shadow: var(--ml-shadow);
}

.ml-cmp-card--ours {
  border-color: var(--ml-accent-border);
  background: linear-gradient(180deg, var(--ml-accent-soft) 0%, var(--ml-surface) 60%);
}

.ml-cmp-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
}

.ml-cmp-name {
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--ml-ink);
}

.ml-cmp-tag {
  font-family: var(--font-mono);
  font-size: 0.70rem;
  padding: 3px 8px;
  border-radius: 6px;
  background: var(--ml-surface-2);
  color: var(--ml-muted);
  border: 1px solid var(--ml-border);
  white-space: nowrap;
}

.ml-cmp-card--ours .ml-cmp-tag {
  background: var(--ml-accent-soft);
  color: var(--ml-accent);
  border-color: var(--ml-accent-border);
}

.ml-cmp-body {
  font-family: 'Noto Sans Meetei Mayek', var(--font-mono);
  font-size: 1.02rem;
  line-height: 1.65;
  white-space: pre-wrap;
  word-break: break-word;
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--ml-surface-2);
  color: var(--ml-ink);
  margin: 0;
}

.ml-cmp-body--fail {
  font-family: var(--font-mono);
  font-size: 0.84rem;
  color: var(--ml-muted);
}

@media (max-width: 640px) {
  .gradio-container {
    padding: 8px 12px 32px 12px !important;
  }
  .ml-title {
    font-size: 1.32rem;
  }
  .ml-header {
    padding: 6px 0 14px 0;
    margin-bottom: 14px;
  }
  .tab-nav button,
  [role="tab"] {
    font-size: 0.84rem !important;
    padding: 9px 11px !important;
  }
}
"""


def _build_theme():
    try:
        return gr.themes.Base(
            primary_hue=gr.themes.colors.teal,
            secondary_hue=gr.themes.colors.slate,
            neutral_hue=gr.themes.colors.slate,
            font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "system-ui", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
        )
    except Exception:
        return None


def _render_empty_html(message: str) -> str:
    return f'<div class="ml-empty-state">{html.escape(message)}</div>'


def _render_telemetry_html(items: List[Tuple[str, str, bool]]) -> str:
    pills = []
    for label, val, accent in items:
        cls = "ml-stat ml-stat--accent" if accent else "ml-stat"
        pills.append(f'<div class="{cls}"><span>{html.escape(label)}</span><strong>{html.escape(val)}</strong></div>')
    return f'<div class="ml-telemetry">{"".join(pills)}</div>'


def _render_line_cards_html(
    src_texts: List[str],
    translations: List[str],
    confs: List[float],
) -> str:
    if not src_texts:
        return _render_empty_html("No Meetei Mayek text lines detected. Try toggling Single Cropped Line mode.")

    blocks: List[str] = []
    joined_trans = " ".join(t.strip() for t in translations if t and t.strip())
    if len(src_texts) > 1 and joined_trans:
        blocks.append(
            '<div class="ml-passage-card">'
            '<div class="ml-passage-label">Full Translated Passage</div>'
            f'<div class="ml-passage-text">{html.escape(joined_trans)}</div>'
            "</div>"
        )

    for idx, (src, tgt, conf) in enumerate(zip(src_texts, translations, confs), start=1):
        src_clean = html.escape(src) if src else "—"
        tgt_clean = html.escape(tgt) if tgt else "—"
        blocks.append(
            '<div class="ml-line-card">'
            '  <div class="ml-line-top">'
            f'    <span class="ml-line-idx">LINE {idx:02d}</span>'
            f'    <span class="ml-conf-pill">{conf * 100:.0f}%</span>'
            "  </div>"
            f'  <div class="ml-mtei-text">{src_clean}</div>'
            f'  <div class="ml-trans-text">{tgt_clean}</div>'
            "</div>"
        )
    return f'<div class="ml-results-stack">{"".join(blocks)}</div>'


def _render_comparison_html(
    mf_joined: str,
    ms_line: float,
    eo_joined: str,
    tess_joined: str,
) -> str:
    return (
        '<div class="ml-cmp-stack">'
        '  <div class="ml-cmp-card ml-cmp-card--ours">'
        '    <div class="ml-cmp-head">'
        '      <span class="ml-cmp-name">MayekFormer-2D v2 (Ours)</span>'
        f'      <span class="ml-cmp-tag">Native mni_Mtei · {ms_line:.1f} ms/line</span>'
        "    </div>"
        f'    <pre class="ml-cmp-body">{html.escape(mf_joined or "(no text detected)")}</pre>'
        "  </div>"
        '  <div class="ml-cmp-card">'
        '    <div class="ml-cmp-head">'
        '      <span class="ml-cmp-name">EasyOCR</span>'
        '      <span class="ml-cmp-tag">bn + en · no native mni_Mtei</span>'
        "    </div>"
        f'    <pre class="ml-cmp-body ml-cmp-body--fail">{html.escape(eo_joined)}</pre>'
        "  </div>"
        '  <div class="ml-cmp-card">'
        '    <div class="ml-cmp-head">'
        '      <span class="ml-cmp-name">Tesseract OCR</span>'
        '      <span class="ml-cmp-tag">default · no wild scene mni_Mtei</span>'
        "    </div>"
        f'    <pre class="ml-cmp-body ml-cmp-body--fail">{html.escape(tess_joined)}</pre>'
        "  </div>"
        "</div>"
    )


class MayekTranslator:
    """Translates Meetei Mayek to English / Hindi / Bengali-script with automatic ungated fallback."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.backend = "aksharamukha_only"
        self._it2_model = None
        self._it2_tok = None
        self._it2_proc = None
        self._it2_use_cache = True
        self._nllb_model = None
        self._nllb_tok = None
        self._init_backends()

    def _load_nllb(self) -> bool:
        if self._nllb_model is not None:
            return True
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore

            model_id = "facebook/nllb-200-distilled-600M"
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self._nllb_tok = AutoTokenizer.from_pretrained(model_id, src_lang="mni_Beng")
            self._nllb_model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(
                device=self.device, dtype=dtype
            )
            self._nllb_model.eval()
            if self.backend == "aksharamukha_only":
                self.backend = "nllb-200-ungated"
            print(f"[Translator] Loaded ungated NLLB-200 ({dtype}): Aksharamukha + {model_id}.")
            return True
        except Exception as exc:
            print(f"[Translator] NLLB fallback unavailable ({exc}); Bengali transliteration only.")
            return False

    def _init_backends(self) -> None:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        # 1. Preferred: AI4Bharat IndicTrans2 (requires HF_TOKEN if gated)
        if hf_token:
            try:
                from IndicTransToolkit import IndicProcessor  # type: ignore
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore

                model_id = "ai4bharat/indictrans2-indic-en-dist-200M"
                self._it2_tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=hf_token)
                self._it2_model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_id, trust_remote_code=True, token=hf_token
                ).to(device=self.device, dtype=dtype)
                self._it2_model.eval()
                self._it2_proc = IndicProcessor(inference=True)
                self.backend = "indictrans2-200m"
                print(f"[Translator] Loaded {model_id} ({dtype}).")
                return
            except Exception as exc:
                print(f"[Translator] IndicTrans2 unavailable ({exc}); falling back to ungated NLLB-200.")

        # 2. Ungated Fallback: Aksharamukha (mni_Mtei -> mni_Beng) + NLLB-200-distilled-600M
        self._load_nllb()

    @staticmethod
    def to_bengali_script(text: str) -> str:
        try:
            from aksharamukha import transliterate  # type: ignore

            return str(transliterate.process("MeeteiMayek", "Bengali", text))
        except Exception:
            return text

    @torch.no_grad()
    def translate(self, texts: List[str], target_lang: str = "eng_Latn") -> List[str]:
        if not texts:
            return []
        if target_lang == "mni_Beng":
            return [self.to_bengali_script(t) if t.strip() else "" for t in texts]

        non_empty_idx = [i for i, t in enumerate(texts) if t.strip()]
        if not non_empty_idx:
            return [""] * len(texts)
        active_texts = [texts[i] for i in non_empty_idx]

        def _scatter(translated: List[str]) -> List[str]:
            out = [""] * len(texts)
            for idx, val in zip(non_empty_idx, translated):
                out[idx] = val
            return out

        if self._it2_model is not None and target_lang == "eng_Latn":
            batch = self._it2_proc.preprocess_batch(active_texts, src_lang="mni_Mtei", tgt_lang="eng_Latn")
            enc = self._it2_tok(batch, truncation=True, padding="longest", return_tensors="pt").to(self.device)
            if self._it2_use_cache:
                try:
                    gen = self._it2_model.generate(**enc, max_new_tokens=96, num_beams=4, use_cache=True)
                except Exception as exc:
                    print(f"[Translator] IndicTrans2 generate(use_cache=True) failed ({exc}); switching to use_cache=False.")
                    self._it2_use_cache = False
                    gen = self._it2_model.generate(**enc, max_new_tokens=96, num_beams=4, use_cache=False)
            else:
                gen = self._it2_model.generate(**enc, max_new_tokens=96, num_beams=4, use_cache=False)
            decoded = self._it2_tok.batch_decode(gen, skip_special_tokens=True)
            return _scatter(self._it2_proc.postprocess_batch(decoded, lang="eng_Latn"))

        if target_lang == "hin_Deva" and self._nllb_model is None:
            self._load_nllb()

        if self._nllb_model is not None:
            beng_texts = [self.to_bengali_script(t) for t in active_texts]
            tgt_code = "hin_Deva" if target_lang == "hin_Deva" else "eng_Latn"
            enc = self._nllb_tok(beng_texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            bos_id = self._nllb_tok.convert_tokens_to_ids(tgt_code)
            gen = self._nllb_model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=96, num_beams=3)
            return _scatter(self._nllb_tok.batch_decode(gen, skip_special_tokens=True))

        return _scatter([f"[mni_Beng] {self.to_bengali_script(t)}" for t in active_texts])


class MayekLensPoC:
    def __init__(self, checkpoint_path: Optional[Path]) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab = MeeteiMayekVocab()
        self.model = self._load_model(checkpoint_path)
        self.translator = MayekTranslator(self.device)
        self._craft_reader = None
        self._easyocr_mni = None

    def _load_model(self, ckpt_path: Optional[Path]) -> MayekFormer2D:
        if ckpt_path is not None and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            cfg = MayekFormerConfig(**ckpt["model_config"])
            model = MayekFormer2D(cfg, self.vocab).to(self.device)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            print(f"[MayekLensPoC] Loaded checkpoint: {ckpt_path} (best_acc={ckpt.get('best_acc', 0)*100:.2f}%)")
            return model
        print("[MayekLensPoC] WARNING: No checkpoint supplied; running randomly initialized model (UI preview only).")
        model = MayekFormer2D(MayekFormerConfig(), self.vocab).to(self.device)
        model.eval()
        return model

    def _get_craft(self):
        if self._craft_reader is None:
            import easyocr  # type: ignore

            self._craft_reader = easyocr.Reader(
                ["en"], recognizer=False, gpu=torch.cuda.is_available(), verbose=False
            )
        return self._craft_reader

    def _get_easyocr_baseline(self):
        if self._easyocr_mni is None:
            import easyocr  # type: ignore

            self._easyocr_mni = easyocr.Reader(["bn", "en"], gpu=torch.cuda.is_available(), verbose=False)
        return self._easyocr_mni

    def detect_lines(self, image_rgb: np.ndarray, single_line_mode: bool = False) -> List[Tuple[int, int, int, int]]:
        h, w = image_rgb.shape[:2]
        if single_line_mode:
            return [(0, 0, w, h)]
        try:
            reader = self._get_craft()
            horiz_list, free_list = reader.detect(image_rgb, width_ths=1.2, ycenter_ths=0.55)
            boxes: List[Tuple[int, int, int, int]] = []
            for x0, x1, y0, y1 in horiz_list[0]:
                line_h = max(1, int(y1 - y0))
                pad_x = max(5, int(line_h * 0.14))
                # Generous top headroom preserves high Cheitap / Nung (U+ABEA) marks on tall bases
                pad_top = max(7, int(line_h * 0.26))
                pad_bot = max(5, int(line_h * 0.18))
                bx0, by0 = max(0, int(x0) - pad_x), max(0, int(y0) - pad_top)
                bx1, by1 = min(w, int(x1) + pad_x), min(h, int(y1) + pad_bot)
                if bx1 - bx0 >= 16 and by1 - by0 >= 12:
                    boxes.append((bx0, by0, bx1, by1))
            for poly in free_list[0]:
                pts = np.array(poly, dtype=np.int32)
                bx0, by0 = max(0, int(pts[:, 0].min()) - 6), max(0, int(pts[:, 1].min()) - 8)
                bx1, by1 = min(w, int(pts[:, 0].max()) + 6), min(h, int(pts[:, 1].max()) + 6)
                if bx1 - bx0 >= 16 and by1 - by0 >= 12:
                    boxes.append((bx0, by0, bx1, by1))
            if boxes:
                boxes.sort(key=lambda b: (b[1] // 24, b[0]))
                return boxes
        except Exception as exc:
            print(f"[detect_lines] CRAFT fallback triggered: {exc}")
        return [(0, 0, w, h)]

    @torch.no_grad()
    def recognize_crops(self, image_rgb: np.ndarray, boxes: List[Tuple[int, int, int, int]], mode: str = "ultra") -> Tuple[List[str], List[float], float]:
        t0 = time.perf_counter()
        texts: List[str] = []
        confs: List[float] = []
        for x0, y0, x1, y1 in boxes:
            crop = Image.fromarray(image_rgb[y0:y1, x0:x1])
            scaled_w = int(round(crop.width * (self.model.config.img_height / max(crop.height, 1))))
            bucket = pick_width_bucket(scaled_w)
            tensor = preprocess_line_image(crop, self.model.config.img_height, bucket).unsqueeze(0).to(self.device)
            if mode == "fast_ctc":
                out_t, _, out_c = self.model.predict_fast_ctc(tensor)
                texts.append(out_t[0])
                c_list = out_c[0]
                confs.append(sum(c_list) / max(len(c_list), 1))
            else:
                out_t, out_c = self.model.predict_ultra_refine(tensor)
                texts.append(out_t[0])
                confs.append(out_c[0])
        ms_per_line = (time.perf_counter() - t0) * 1000.0 / max(len(boxes), 1)
        return texts, confs, ms_per_line

    def run_lens(
        self,
        image_np: Optional[np.ndarray],
        target_lang: str,
        decode_mode: str,
        single_line: bool,
    ):
        if image_np is None:
            return None, _render_empty_html("Upload or snap a Meetei Mayek textbook, newspaper, or signboard photo."), ""
        boxes = self.detect_lines(image_np, single_line_mode=single_line)
        src_texts, confs, ms_line = self.recognize_crops(image_np, boxes, mode=decode_mode)
        translations = self.translator.translate(src_texts, target_lang=target_lang)

        overlay_items = [
            OverlayBox(box=b, source_text=s, translated_text=t, confidence=c)
            for b, s, t, c in zip(boxes, src_texts, translations, confs)
        ]
        overlay_img = render_ar_overlay(image_np, overlay_items, target_lang=target_lang)

        cards_html = _render_line_cards_html(src_texts, translations, confs)
        stats_html = _render_telemetry_html(
            [
                ("Lines", str(len(boxes)), False),
                ("OCR", f"{ms_line:.1f} ms/line", True),
                ("Mode", "OrthoRefine-2D" if decode_mode == "ultra" else "Fast CTC", False),
                ("MT", self.translator.backend, False),
            ]
        )
        return overlay_img, cards_html, stats_html

    def run_baseline_comparison(self, image_np: Optional[np.ndarray], single_line: bool):
        if image_np is None:
            return _render_empty_html("Upload any Meetei Mayek photo to compare MayekFormer-2D v2 against EasyOCR and Tesseract.")
        boxes = self.detect_lines(image_np, single_line_mode=single_line)
        mf_texts, _, ms_line = self.recognize_crops(image_np, boxes, mode="ultra")
        mf_joined = "\n".join(t for t in mf_texts if t)

        try:
            reader = self._get_easyocr_baseline()
            eo_res = reader.readtext(image_np, detail=0)
            eo_joined = "\n".join(eo_res) if eo_res else "(empty / unreadable)"
        except Exception as exc:
            eo_joined = f"(EasyOCR unavailable: {exc})"

        tess_joined = "(Tesseract binary not installed)"
        if shutil.which("tesseract"):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                Image.fromarray(image_np).save(tf.name)
                try:
                    proc = subprocess.run(
                        ["tesseract", tf.name, "stdout", "--psm", "6"],
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    tess_joined = proc.stdout.strip() or "(empty output)"
                except Exception as exc:
                    tess_joined = f"(Tesseract error: {exc})"
                finally:
                    Path(tf.name).unlink(missing_ok=True)

        return _render_comparison_html(mf_joined, ms_line, eo_joined, tess_joined)

    def run_sheet_extractor(self, sheet_np: Optional[np.ndarray]):
        if sheet_np is None:
            return None, None, _render_empty_html("Upload a phone photo of a filled 56-Char MayekLens A4 sheet.")
        try:
            bgr = cv2.cvtColor(sheet_np, cv2.COLOR_RGB2BGR)
            res = extract_sheet_glyphs(bgr, dpi=220, glyph_size=112)
            rect_rgb = cv2.cvtColor(res.rectified_a4, cv2.COLOR_BGR2RGB)
            status_html = _render_telemetry_html(
                [
                    ("ArUco Markers", f"{res.markers_found}/4", True),
                    ("Glyphs Extracted", f"{res.filled_count}/56", False),
                    ("Guide Removal", "Active", False),
                ]
            )
            return res.contact_sheet, rect_rgb, status_html
        except Exception as exc:
            return None, None, _render_empty_html(f"Extraction Notice: {exc}")


def build_ui(app: MayekLensPoC) -> gr.Blocks:
    gpu_raw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_short = gpu_raw.replace("NVIDIA ", "").replace("Tesla ", "")
    params_m = app.model.count_parameters()["total"] / 1e6

    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": "MayekLens — NIELIT Imphal R&D PoC"}
    if "css" in blocks_sig:
        blocks_kwargs["css"] = CUSTOM_CSS
    if "head" in blocks_sig:
        blocks_kwargs["head"] = HEAD_HTML
    if "theme" in blocks_sig:
        theme = _build_theme()
        if theme is not None:
            blocks_kwargs["theme"] = theme

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f"""
            <header class="ml-header">
              <div class="ml-brand">
                <div class="ml-title-row">
                  <span class="ml-dot"></span>
                  <h1 class="ml-title">MayekLens</h1>
                </div>
                <div class="ml-sub">Script-Native Meetei Mayek 2D OCR &amp; In-Place Visual Translator · NIELIT Imphal</div>
              </div>
              <div class="ml-meta-badges">
                <span class="ml-badge ml-badge--accent">MayekFormer-2D · {params_m:.1f}M</span>
                <span class="ml-badge">{html.escape(gpu_short)}</span>
              </div>
            </header>
            """
        )

        with gr.Tabs():
            with gr.Tab("Lens"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=280):
                        gr.HTML('<div class="ml-eyebrow">Source Image</div>')
                        in_img = gr.Image(
                            show_label=False,
                            type="numpy",
                            elem_classes=["ml-image-frame"],
                        )
                        with gr.Group(elem_classes=["ml-panel"]):
                            with gr.Row():
                                tgt_lang = gr.Dropdown(
                                    choices=[
                                        ("English", "eng_Latn"),
                                        ("Bengali Script (Manipuri)", "mni_Beng"),
                                        ("Hindi", "hin_Deva"),
                                    ],
                                    value="eng_Latn",
                                    label="Target Language",
                                )
                                dec_mode = gr.Radio(
                                    choices=[("Ultra (2D Refine)", "ultra"), ("Fast (CTC)", "fast_ctc")],
                                    value="ultra",
                                    label="Decoder",
                                )
                            single_line = gr.Checkbox(
                                label="Single cropped line (bypass CRAFT line detector)",
                                value=False,
                            )
                        run_btn = gr.Button("Translate In-Place", variant="primary", size="lg")

                    with gr.Column(scale=7, min_width=300):
                        gr.HTML('<div class="ml-eyebrow">In-Place AR Translation Overlay</div>')
                        out_overlay = gr.Image(
                            show_label=False,
                            elem_classes=["ml-image-frame"],
                        )
                        out_stats = gr.HTML()
                        out_cards = gr.HTML(
                            _render_empty_html("Upload a Meetei Mayek photo and tap Translate In-Place.")
                        )

                run_btn.click(
                    fn=app.run_lens,
                    inputs=[in_img, tgt_lang, dec_mode, single_line],
                    outputs=[out_overlay, out_cards, out_stats],
                )

            with gr.Tab("vs. Baselines"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=280):
                        gr.HTML('<div class="ml-eyebrow">Test Photo</div>')
                        cmp_img = gr.Image(
                            show_label=False,
                            type="numpy",
                            elem_classes=["ml-image-frame"],
                        )
                        cmp_single = gr.Checkbox(label="Single cropped line", value=False)
                        cmp_btn = gr.Button("Run Side-by-Side Comparison", variant="primary", size="lg")
                    with gr.Column(scale=7, min_width=300):
                        gr.HTML('<div class="ml-eyebrow">Engine Output Comparison</div>')
                        cmp_out = gr.HTML(
                            _render_empty_html("Compare MayekFormer-2D v2 against EasyOCR and Tesseract on the same photo.")
                        )
                cmp_btn.click(fn=app.run_baseline_comparison, inputs=[cmp_img, cmp_single], outputs=[cmp_out])

            with gr.Tab("56-Char Sheet"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=260):
                        gr.HTML('<div class="ml-eyebrow">Filled A4 Sheet Photo</div>')
                        sheet_in = gr.Image(
                            show_label=False,
                            type="numpy",
                            elem_classes=["ml-image-frame"],
                        )
                        sheet_btn = gr.Button("Rectify & Extract 56 Glyphs", variant="primary", size="lg")
                        sheet_status = gr.HTML()
                    with gr.Column(scale=8, min_width=300):
                        with gr.Row():
                            with gr.Column():
                                gr.HTML('<div class="ml-eyebrow">Extracted 7×8 Glyph Sheet</div>')
                                contact_out = gr.Image(show_label=False, elem_classes=["ml-image-frame"])
                            with gr.Column():
                                gr.HTML('<div class="ml-eyebrow">ArUco-Rectified Canvas</div>')
                                rect_out = gr.Image(show_label=False, elem_classes=["ml-image-frame"])
                sheet_btn.click(fn=app.run_sheet_extractor, inputs=[sheet_in], outputs=[contact_out, rect_out, sheet_status])

    return demo


def launch_app(
    checkpoint_path: Optional[Path] = None,
    share: bool = True,
    port: int = 7860,
    prevent_thread_lock: bool = False,
):
    app = MayekLensPoC(checkpoint_path=checkpoint_path)
    demo = build_ui(app)

    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    launch_sig = inspect.signature(demo.launch).parameters
    launch_kwargs = {
        "server_name": "0.0.0.0",
        "server_port": port,
        "share": share,
        "prevent_thread_lock": prevent_thread_lock,
    }
    if "css" not in blocks_sig and "css" in launch_sig:
        launch_kwargs["css"] = CUSTOM_CSS
    if "head" not in blocks_sig and "head" in launch_sig:
        launch_kwargs["head"] = HEAD_HTML
    if "theme" not in blocks_sig and "theme" in launch_sig:
        theme = _build_theme()
        if theme is not None:
            launch_kwargs["theme"] = theme

    result = demo.launch(**launch_kwargs)
    return demo, app, result


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch MayekLens Week-1 HoD PoC Gradio app.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    launch_app(checkpoint_path=args.checkpoint, share=args.share, port=args.port, prevent_thread_lock=False)


if __name__ == "__main__":
    main()
