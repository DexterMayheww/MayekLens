"""MayekLens — Week-1 HoD Institutional Approval Live PoC Web App (Colab T4/L4).

Intentional Minimalist, mobile-first & native dark-mode Gradio interface showcasing:
  Tab 1 (Photo): Upload or one-tap Direct Phone Camera -> CRAFT line detection ->
         MayekFormer-2D v2 -> Meiteilon Sentence/Paragraph Grouping (॥ / ? / ! / gaps) ->
         IndicTrans2 / Aksharamukha / NLLB -> Word-Wrapped Multi-Line AR Overlay.
  Tab 2 (Live AR): Google Lens-style continuous rear camera viewfinder (never closes!)
         with real-time Fast-CTC recognition & live floating translation HUD popup.
  Tab 3 (Compare): Side-by-side MayekFormer-2D v2 vs. EasyOCR & Tesseract.
  Tab 4 (Sheet): 56-Char ArUco Handwriting Sheet rectifier & glyph extractor.

Usage on Colab Pro (T4 recommended during pitch to minimize CU burn):
    python demo/hod_poc_app.py --checkpoint /content/drive/MyDrive/MayekLens/checkpoints/week1_poc/best.pt --share
"""

from __future__ import annotations

import argparse
import base64
import html
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from demo.lens_ui import (
    LENS_CSS,
    LENS_HEAD_JS,
    NATIVE_CAMERA_WITH_CROP_JS,
    OPEN_FULLSCREEN_LENS_JS,
    OPEN_PHOTO_CROP_JS,
)
from demo.overlay_renderer import OverlayBlock, render_detection_boxes_overlay, render_paragraph_overlay
from mayek_ocr.data.dataset import pick_width_bucket, preprocess_line_image
from mayek_ocr.data.sheet_to_font import extract_sheet_glyphs
from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.orientation import OrientationResult, count_meetei_chars, detect_and_orient_image
from mayek_ocr.postprocess import (
    ParagraphBlock,
    SentenceGroup,
    filter_meetei_noise_lines,
    group_lines_to_paragraphs_and_sentences,
)
from mayek_ocr.unicode_grammar import MeeteiMayekVocab

HEAD_HTML = (
    """
<meta name="color-scheme" content="light dark" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+Meetei+Mayek:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
"""
    + LENS_HEAD_JS
)

CUSTOM_CSS = LENS_CSS + """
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
  --button-secondary-background-fill: var(--ml-surface) !important;
  --button-secondary-background-fill-hover: var(--ml-surface-2) !important;
  --button-secondary-text-color: var(--ml-ink) !important;
  --button-secondary-border-color: var(--ml-border-strong) !important;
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

footer {
  opacity: 0.50;
  font-size: 0.74rem !important;
}

/* Editorial Masthead */
.ml-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 10px 18px;
  padding: 8px 0 16px 0;
  margin-bottom: 14px;
  border-bottom: 1px solid var(--ml-border);
}

.ml-brand {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 210px;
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
  font-size: 1.48rem;
  font-weight: 700;
  letter-spacing: -0.035em;
  line-height: 1.1;
  color: var(--ml-ink);
  margin: 0;
}

.ml-sub {
  font-size: 0.82rem;
  color: var(--ml-muted);
  line-height: 1.38;
}

.ml-meta-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px;
}

.ml-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 0.71rem;
  font-weight: 500;
  white-space: nowrap;
  padding: 4px 9px;
  border-radius: 7px;
  border: 1px solid var(--ml-border);
  background: var(--ml-surface);
  color: var(--ml-ink-2);
}

.ml-badge--accent {
  color: var(--ml-accent);
  background: var(--ml-accent-soft);
  border-color: var(--ml-accent-border);
}

/* Compact 4-Tab Bar — fits cleanly on 360px phones without "..." overflow */
.tab-nav,
[role="tablist"] {
  border-bottom: 1px solid var(--ml-border) !important;
  gap: 2px !important;
  margin-bottom: 16px !important;
  flex-wrap: nowrap !important;
  overflow-x: auto !important;
}

.tab-nav button,
[role="tab"] {
  font-family: var(--font) !important;
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  color: var(--ml-muted) !important;
  padding: 9px 12px !important;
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

.ml-eyebrow {
  font-family: var(--font-mono);
  font-size: 0.69rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ml-muted);
  margin: 2px 0 6px 2px;
}

.ml-panel,
.ml-settings,
.ml-image-frame {
  border-radius: 14px !important;
  border: 1px solid var(--ml-border) !important;
  background: var(--ml-surface) !important;
  box-shadow: var(--ml-shadow) !important;
  overflow: hidden !important;
}

/* Compact Collapsible Settings Panel */
.ml-settings {
  border-radius: 12px !important;
}

.ml-settings > button.label-wrap,
.ml-settings .label-wrap {
  padding: 10px 14px !important;
  font-family: var(--font-mono) !important;
  font-size: 0.74rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  color: var(--ml-ink-2) !important;
  background: var(--ml-surface) !important;
}

.ml-settings .label-wrap:hover {
  color: var(--ml-accent) !important;
}

.ml-settings .wrap {
  padding: 6px 12px 12px 12px !important;
  border-top: 1px solid var(--ml-border) !important;
}

.ml-passage-text--mtei {
  font-family: 'Noto Sans Meetei Mayek', var(--font);
  font-size: 1.12rem;
  line-height: 1.65;
  font-weight: 500;
}

.ml-live-mtei--hero {
  font-family: 'Noto Sans Meetei Mayek', var(--font);
  font-size: 1.24rem;
  line-height: 1.65;
  color: var(--ml-ink);
  padding: 11px 13px;
  border-radius: 9px;
  background: var(--ml-surface-2);
  word-break: break-word;
}

.ml-image-frame .image-container,
.ml-image-frame img,
.ml-image-frame video {
  border-radius: 12px !important;
}

.ml-live-cam video {
  max-height: 440px !important;
  object-fit: cover !important;
}

input[type="radio"]:checked,
input[type="checkbox"]:checked {
  accent-color: var(--ml-accent) !important;
  background-color: var(--ml-accent) !important;
  border-color: var(--ml-accent) !important;
}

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

button.secondary {
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
  min-height: 42px !important;
  border: 1px solid var(--ml-accent-border) !important;
  background: var(--ml-accent-soft) !important;
  color: var(--ml-accent) !important;
}

button.secondary:hover {
  background: var(--ml-accent) !important;
  color: #041311 !important;
}

/* Telemetry Strip */
.ml-telemetry {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin: 12px 0 14px 0;
}

.ml-stat {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 8px;
  background: var(--ml-surface);
  border: 1px solid var(--ml-border);
  font-size: 0.77rem;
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

/* Sentence & Passage Editorial Cards */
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
  font-size: 0.98rem;
  line-height: 1.58;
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
  font-size: 0.71rem;
  font-weight: 600;
  color: var(--ml-muted);
  letter-spacing: 0.04em;
}

.ml-conf-pill {
  font-family: var(--font-mono);
  font-size: 0.71rem;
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
  padding: 9px 11px;
  border-radius: 8px;
  background: var(--ml-surface-2);
}

.ml-trans-text {
  font-size: 0.95rem;
  line-height: 1.52;
  color: var(--ml-ink-2);
  padding: 0 2px;
}

.ml-empty-state {
  padding: 24px 16px;
  text-align: center;
  border-radius: 12px;
  border: 1px dashed var(--ml-border-strong);
  background: var(--ml-surface);
  color: var(--ml-muted);
  font-size: 0.87rem;
  line-height: 1.5;
}

/* Google Lens Live HUD Popup */
@keyframes mlPulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.88); }
}

.ml-live-hud {
  padding: 15px 16px;
  border-radius: 14px;
  background: var(--ml-surface);
  border: 1px solid var(--ml-border);
  box-shadow: var(--ml-shadow);
  transition: border-color 0.2s ease, background 0.2s ease;
}

.ml-live-hud--locked {
  border-color: var(--ml-accent-border);
  background: linear-gradient(180deg, var(--ml-accent-soft) 0%, var(--ml-surface) 48%);
}

.ml-live-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
}

.ml-live-status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--ml-muted);
}

.ml-live-hud--locked .ml-live-status {
  color: var(--ml-accent);
}

.ml-live-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--ml-muted);
}

.ml-live-hud--locked .ml-live-dot {
  background: var(--ml-accent);
  animation: mlPulse 1.6s ease-in-out infinite;
}

.ml-live-translation {
  font-size: 1.08rem;
  font-weight: 600;
  line-height: 1.5;
  color: var(--ml-ink);
  margin-bottom: 10px;
}

.ml-live-mtei {
  font-family: 'Noto Sans Meetei Mayek', var(--font);
  font-size: 1.04rem;
  line-height: 1.6;
  color: var(--ml-ink-2);
  padding: 9px 11px;
  border-radius: 8px;
  background: var(--ml-surface-2);
  word-break: break-word;
}

/* Baseline Comparison Cards (Tab 3) */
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
    padding: 8px 10px 32px 10px !important;
  }
  .ml-title {
    font-size: 1.3rem;
  }
  .ml-header {
    padding: 6px 0 12px 0;
    margin-bottom: 12px;
  }
  .tab-nav button,
  [role="tab"] {
    font-size: 0.80rem !important;
    padding: 8px 9px !important;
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


def _rear_webcam_options():
    if hasattr(gr, "WebcamOptions"):
        return gr.WebcamOptions(
            mirror=False,
            constraints={
                "video": {
                    "facingMode": {"ideal": "environment"},
                    "width": {"ideal": 1280},
                    "height": {"ideal": 720},
                }
            },
        )
    return None


def _count_meetei_chars(text: str) -> int:
    return count_meetei_chars(text)


def _render_empty_html(message: str) -> str:
    return f'<div class="ml-empty-state">{html.escape(message)}</div>'


def _render_telemetry_html(items: List[Tuple[str, str, bool]]) -> str:
    pills = []
    for label, val, accent in items:
        cls = "ml-stat ml-stat--accent" if accent else "ml-stat"
        pills.append(f'<div class="{cls}"><span>{html.escape(label)}</span><strong>{html.escape(val)}</strong></div>')
    return f'<div class="ml-telemetry">{"".join(pills)}</div>'


def _render_sentence_cards_html(
    sentences: List[SentenceGroup],
    show_translation: bool = True,
    grouped: bool = True,
) -> str:
    if not sentences:
        return _render_empty_html("No Meetei Mayek text detected. Try adjusting Orientation or Single Line in Settings.")

    blocks: List[str] = []
    if show_translation:
        joined_trans = " ".join(s.translated_text.strip() for s in sentences if s.translated_text.strip())
        if len(sentences) > 1 and joined_trans:
            blocks.append(
                '<div class="ml-passage-card">'
                '<div class="ml-passage-label">Full Translated Passage</div>'
                f'<div class="ml-passage-text">{html.escape(joined_trans)}</div>'
                "</div>"
            )
    else:
        joined_src = " ".join(s.text.strip() for s in sentences if s.text.strip())
        if len(sentences) > 1 and joined_src:
            blocks.append(
                '<div class="ml-passage-card">'
                '<div class="ml-passage-label">Full Extracted Meetei Mayek</div>'
                f'<div class="ml-passage-text ml-passage-text--mtei">{html.escape(joined_src)}</div>'
                "</div>"
            )

    for idx, sent in enumerate(sentences, start=1):
        src_clean = html.escape(sent.text) if sent.text else "—"
        n_lines = len(sent.line_boxes)
        if grouped:
            span_tag = f"SENTENCE {idx:02d} · {n_lines} {'LINE' if n_lines == 1 else 'LINES'}"
        else:
            span_tag = f"LINE {idx:02d}"
        trans_row = ""
        if show_translation:
            tgt_clean = html.escape(sent.translated_text) if sent.translated_text else "—"
            trans_row = f'  <div class="ml-trans-text">{tgt_clean}</div>'
        blocks.append(
            '<div class="ml-line-card">'
            '  <div class="ml-line-top">'
            f'    <span class="ml-line-idx">{span_tag}</span>'
            f'    <span class="ml-conf-pill">{sent.confidence * 100:.0f}%</span>'
            "  </div>"
            f'  <div class="ml-mtei-text">{src_clean}</div>'
            f"{trans_row}"
            "</div>"
        )
    return f'<div class="ml-results-stack">{"".join(blocks)}</div>'


def _render_live_hud_html(
    status_label: str,
    locked: bool,
    sentences: Optional[List[SentenceGroup]] = None,
    latency_ms: float = 0.0,
    backend: str = "",
    show_translation: bool = True,
    angle_deg: int = 0,
) -> str:
    cls = "ml-live-hud ml-live-hud--locked" if locked else "ml-live-hud"
    pills: List[str] = []
    if angle_deg:
        pills.append(f'<span class="ml-badge">↻ {angle_deg}°</span>')
    if locked and latency_ms > 0:
        n_s = len(sentences or [])
        unit = "sent" if n_s == 1 else "sents"
        pills.append(f'<span class="ml-conf-pill">{n_s} {unit} · {latency_ms:.0f} ms</span>')
    elif not show_translation:
        pills.append('<span class="ml-badge">OCR Only</span>')
    elif backend:
        pills.append(f'<span class="ml-badge">{html.escape(backend)}</span>')
    meta_html = f'<div class="ml-meta-badges">{"".join(pills)}</div>' if pills else ""

    if not locked or not sentences:
        return (
            f'<div class="{cls}">'
            '  <div class="ml-live-bar">'
            f'    <span class="ml-live-status"><span class="ml-live-dot"></span>{html.escape(status_label)}</span>'
            f"    {meta_html}"
            "  </div>"
            '  <div class="ml-trans-text">Point your rear camera at Meetei Mayek text in portrait or landscape. Text pops up here automatically without closing the camera.</div>'
            "</div>"
        )

    full_mtei = " ".join(s.text.strip() for s in sentences if s.text.strip())
    if show_translation:
        full_trans = " ".join(s.translated_text.strip() for s in sentences if s.translated_text.strip())
        body_html = (
            f'  <div class="ml-live-translation">{html.escape(full_trans or "—")}</div>'
            f'  <div class="ml-live-mtei">{html.escape(full_mtei or "—")}</div>'
        )
    else:
        body_html = f'  <div class="ml-live-mtei--hero">{html.escape(full_mtei or "—")}</div>'

    return (
        f'<div class="{cls}">'
        '  <div class="ml-live-bar">'
        f'    <span class="ml-live-status"><span class="ml-live-dot"></span>{html.escape(status_label)}</span>'
        f"    {meta_html}"
        "  </div>"
        f"{body_html}"
        "</div>"
    )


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
                    gen = self._it2_model.generate(**enc, max_new_tokens=160, num_beams=4, use_cache=True)
                except Exception as exc:
                    print(f"[Translator] IndicTrans2 generate(use_cache=True) failed ({exc}); switching to use_cache=False.")
                    self._it2_use_cache = False
                    gen = self._it2_model.generate(**enc, max_new_tokens=160, num_beams=4, use_cache=False)
            else:
                gen = self._it2_model.generate(**enc, max_new_tokens=160, num_beams=4, use_cache=False)
            decoded = self._it2_tok.batch_decode(gen, skip_special_tokens=True)
            return _scatter(self._it2_proc.postprocess_batch(decoded, lang="eng_Latn"))

        if target_lang == "hin_Deva" and self._nllb_model is None:
            self._load_nllb()

        if self._nllb_model is not None:
            beng_texts = [self.to_bengali_script(t) for t in active_texts]
            tgt_code = "hin_Deva" if target_lang == "hin_Deva" else "eng_Latn"
            enc = self._nllb_tok(beng_texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            bos_id = self._nllb_tok.convert_tokens_to_ids(tgt_code)
            gen = self._nllb_model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=160, num_beams=3)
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

    def detect_lines(
        self,
        image_rgb: np.ndarray,
        single_line_mode: bool = False,
        fallback_full_image: bool = True,
    ) -> List[Tuple[int, int, int, int]]:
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
        return [(0, 0, w, h)] if fallback_full_image else []

    @torch.no_grad()
    def recognize_crops(
        self,
        image_rgb: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
        mode: str = "ultra",
    ) -> Tuple[List[str], List[float], float]:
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

    def orient_image_and_detect(
        self,
        image_rgb: np.ndarray,
        orientation_mode: str = "auto",
        single_line_mode: bool = False,
        hint_angle: Optional[int] = None,
        probe_when_empty: bool = True,
        fallback_full_image: bool = True,
    ) -> OrientationResult:
        def _detect(img: np.ndarray) -> List[Tuple[int, int, int, int]]:
            return self.detect_lines(img, single_line_mode=False, fallback_full_image=False)

        def _score_crops(img: np.ndarray, probe_boxes: List[Tuple[int, int, int, int]]) -> Tuple[List[str], List[float]]:
            texts, confs, _ = self.recognize_crops(img, probe_boxes, mode="fast_ctc")
            return texts, confs

        res = detect_and_orient_image(
            image_rgb=image_rgb,
            detect_fn=_detect,
            score_crops_fn=_score_crops,
            mode=orientation_mode,
            single_line_mode=single_line_mode,
            hint_angle=hint_angle,
            probe_when_empty=probe_when_empty,
        )
        if not res.boxes and fallback_full_image:
            h, w = res.image_rgb.shape[:2]
            res.boxes = [(0, 0, w, h)]
        return res

    @staticmethod
    def _build_line_groups(
        boxes: List[Tuple[int, int, int, int]],
        texts: List[str],
        confs: List[float],
        group_sentences: bool,
    ) -> Tuple[List[ParagraphBlock], List[SentenceGroup]]:
        if group_sentences:
            return group_lines_to_paragraphs_and_sentences(boxes, texts, confs)
        paragraphs: List[ParagraphBlock] = []
        sentences: List[SentenceGroup] = []
        for idx, (box, text, conf) in enumerate(zip(boxes, texts, confs)):
            cleaned = text.strip()
            if not cleaned:
                continue
            sg = SentenceGroup(text=cleaned, line_boxes=[box], paragraph_id=idx, confidence=conf)
            paragraphs.append(ParagraphBlock(paragraph_id=idx, line_boxes=[box], sentences=[sg]))
            sentences.append(sg)
        return paragraphs, sentences

    def run_lens(
        self,
        image_np: Optional[np.ndarray],
        target_lang: str = "eng_Latn",
        decode_mode: str = "ultra",
        single_line: bool = False,
        show_translation: bool = True,
        orientation_mode: str = "auto",
        group_sentences: bool = True,
        show_ar_frames: bool = True,
        filter_noise: bool = True,
    ):
        if image_np is None:
            return None, _render_empty_html("Upload or snap a Meetei Mayek textbook, newspaper, or signboard photo."), ""

        orient = self.orient_image_and_detect(
            image_np,
            orientation_mode=orientation_mode,
            single_line_mode=single_line,
            probe_when_empty=True,
            fallback_full_image=True,
        )
        work_img = orient.image_rgb
        boxes = orient.boxes
        raw_texts, raw_confs, ms_line = self.recognize_crops(work_img, boxes, mode=decode_mode)
        if filter_noise and not single_line:
            boxes, raw_texts, raw_confs = filter_meetei_noise_lines(boxes, raw_texts, raw_confs, enabled=True)
        use_grouping = bool(group_sentences and not single_line)
        paragraphs, sentences = self._build_line_groups(boxes, raw_texts, raw_confs, group_sentences=use_grouping)

        if show_translation and sentences:
            sent_texts = [s.text for s in sentences]
            sent_translations = self.translator.translate(sent_texts, target_lang=target_lang)
            for s, tr in zip(sentences, sent_translations):
                s.translated_text = tr

            overlay_blocks = [
                OverlayBlock(
                    union_box=p.union_box,
                    line_boxes=p.line_boxes,
                    source_text=p.source_text,
                    translated_text=p.translated_text,
                    confidence=sum(s.confidence for s in p.sentences) / max(len(p.sentences), 1),
                )
                for p in paragraphs
                if p.translated_text.strip()
            ]
            overlay_img = render_paragraph_overlay(
                work_img,
                overlay_blocks,
                target_lang=target_lang,
                draw_subtle_frame=bool(show_ar_frames),
            )
        else:
            overlay_img = render_detection_boxes_overlay(
                work_img,
                boxes,
                draw_subtle_frame=bool(show_ar_frames),
            )

        cards_html = _render_sentence_cards_html(
            sentences,
            show_translation=bool(show_translation),
            grouped=use_grouping,
        )
        stat_items: List[Tuple[str, str, bool]] = [
            ("Lines", str(len(boxes)), False),
            ("Sentences" if use_grouping else "Blocks", str(len(sentences)), True),
            ("OCR", f"{ms_line:.1f} ms/line", True),
        ]
        if orient.angle_deg:
            stat_items.append(("Rotated", f"{orient.angle_deg}° CW", True))
        if show_translation:
            stat_items.append(("MT", self.translator.backend, False))
        else:
            stat_items.append(("Mode", "OCR Only", False))

        stats_html = _render_telemetry_html(stat_items)
        return overlay_img, cards_html, stats_html

    def run_lens_roi_json(self, payload_str: str):
        """Handle Full-Screen Google Lens cropped ROI requests (`Select text` or `Translate`)."""
        if not payload_str or not payload_str.strip():
            return "", _render_live_hud_html("Camera Ready", locked=False, backend=self.translator.backend)

        t0 = time.perf_counter()
        req_id = ""
        action = "select"
        try:
            req = json.loads(payload_str)
            req_id = str(req.get("req_id", ""))
            action = str(req.get("action", "select")).lower()
            target_lang = str(req.get("lang", "eng_Latn"))
            orientation_mode = str(req.get("orient", "auto"))
            group_sentences = bool(req.get("group_sentences", True))
            filter_noise = bool(req.get("filter_noise", True))
            b64 = str(req.get("image_b64", ""))
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            img_bytes = base64.b64decode(b64)
            roi_rgb = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
        except Exception as exc:
            err_json = json.dumps(
                {"req_id": req_id, "ok": False, "action": action, "message": f"Invalid crop payload: {exc}"}
            )
            return err_json, _render_live_hud_html("Scan Error", locked=False, backend=self.translator.backend)

        orient = self.orient_image_and_detect(
            roi_rgb,
            orientation_mode=orientation_mode,
            single_line_mode=False,
            probe_when_empty=True,
            fallback_full_image=False,
        )
        work_img = orient.image_rgb
        boxes = orient.boxes
        if not boxes:
            # Fallback to treating tight single-line selection box as a single crop
            h, w = work_img.shape[:2]
            if w >= 24 and h >= 16:
                boxes = [(0, 0, w, h)]
            else:
                res_json = json.dumps(
                    {
                        "req_id": req_id,
                        "ok": False,
                        "action": action,
                        "angle_deg": orient.angle_deg,
                        "confidence": 0.0,
                        "latency_ms": (time.perf_counter() - t0) * 1000.0,
                        "message": "No text detected inside the selected box.",
                    }
                )
                return res_json, _render_live_hud_html("No Text Found", locked=False, backend=self.translator.backend)

        raw_texts, raw_confs, _ = self.recognize_crops(work_img, boxes[:14], mode="ultra")
        if filter_noise:
            boxes, raw_texts, raw_confs = filter_meetei_noise_lines(boxes[:14], raw_texts, raw_confs, enabled=True)

        _, sentences = self._build_line_groups(boxes, raw_texts, raw_confs, group_sentences=group_sentences)
        valid_sentences = [s for s in sentences if _count_meetei_chars(s.text) >= 1 and s.confidence >= 0.40]
        if not valid_sentences:
            res_json = json.dumps(
                {
                    "req_id": req_id,
                    "ok": False,
                    "action": action,
                    "angle_deg": orient.angle_deg,
                    "confidence": 0.0,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "message": "No Meetei Mayek detected in that region. Adjust the corners over the text.",
                }
            )
            return res_json, _render_live_hud_html("No Meetei Mayek Found", locked=False, backend=self.translator.backend)

        show_translation = action == "translate"
        if show_translation:
            translations = self.translator.translate([s.text for s in valid_sentences], target_lang=target_lang)
            for s, tr in zip(valid_sentences, translations):
                s.translated_text = tr

        mtei_text = "\n".join(s.text for s in valid_sentences if s.text.strip())
        trans_text = " ".join(s.translated_text for s in valid_sentences if s.translated_text.strip())
        avg_conf = sum(s.confidence for s in valid_sentences) / max(len(valid_sentences), 1)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        res_json = json.dumps(
            {
                "req_id": req_id,
                "ok": True,
                "action": action,
                "mtei": mtei_text,
                "translation": trans_text,
                "angle_deg": orient.angle_deg,
                "confidence": avg_conf,
                "latency_ms": latency_ms,
            },
            ensure_ascii=False,
        )
        hud_html = _render_live_hud_html(
            "Lens Translated" if show_translation else "Lens Text Selected",
            locked=True,
            sentences=valid_sentences,
            latency_ms=latency_ms,
            backend=self.translator.backend,
            show_translation=show_translation,
            angle_deg=orient.angle_deg,
        )
        return res_json, hud_html

    def run_live_frame(
        self,
        frame_rgb: Optional[np.ndarray],
        target_lang: str = "eng_Latn",
        show_ar_preview: bool = False,
        state: Optional[Dict[str, Any]] = None,
        show_translation: bool = True,
        orientation_mode: str = "auto",
        group_sentences: bool = True,
        min_conf: float = 0.45,
    ):
        st: Dict[str, Any] = dict(state or {})
        if frame_rgb is None:
            hud = _render_live_hud_html(
                "Camera Ready",
                locked=False,
                backend=self.translator.backend,
                show_translation=bool(show_translation),
            )
            return hud, (st.get("last_ar") if show_ar_preview else None), st

        # Downscale large webcam frames for low-latency live recognition
        h, w = frame_rgb.shape[:2]
        max_dim = max(h, w)
        if max_dim > 960:
            scale = 960.0 / max_dim
            work = cv2.resize(frame_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            work = frame_rgb

        sig = cv2.resize(cv2.cvtColor(work, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        cur_cfg = (
            target_lang,
            bool(show_translation),
            orientation_mode,
            bool(group_sentences),
            round(float(min_conf), 2),
            bool(show_ar_preview),
        )
        prev_sig = st.get("sig")
        if prev_sig is not None and st.get("cfg") == cur_cfg and st.get("last_hud"):
            diff = float(np.mean(np.abs(sig - prev_sig)))
            # Scene unchanged — keep locked popup steady with zero GPU cost
            if diff < 3.5:
                return st["last_hud"], (st.get("last_ar") if show_ar_preview else None), st

        t0 = time.perf_counter()
        orient = self.orient_image_and_detect(
            work,
            orientation_mode=orientation_mode,
            single_line_mode=False,
            hint_angle=st.get("angle_deg"),
            probe_when_empty=False,
            fallback_full_image=False,
        )
        work_oriented = orient.image_rgb
        boxes = orient.boxes
        if not boxes:
            st["sig"] = sig
            st["cfg"] = cur_cfg
            st["angle_deg"] = 0
            hud = _render_live_hud_html(
                "Scanning for Meetei Mayek…",
                locked=False,
                backend=self.translator.backend,
                show_translation=bool(show_translation),
            )
            st["last_hud"] = hud
            return hud, (st.get("last_ar") if show_ar_preview else None), st

        # Cap live frame to top 10 lines for snappy responsiveness
        boxes = boxes[:10]
        raw_texts, raw_confs, _ = self.recognize_crops(work_oriented, boxes, mode="fast_ctc")
        boxes, raw_texts, raw_confs = filter_meetei_noise_lines(boxes, raw_texts, raw_confs, enabled=True)
        paragraphs, sentences = self._build_line_groups(
            boxes,
            raw_texts,
            raw_confs,
            group_sentences=bool(group_sentences),
        )

        # Require genuine Meetei Mayek glyphs so non-text background objects don't trigger false popups
        conf_cut = float(min_conf)
        valid_sentences = [s for s in sentences if _count_meetei_chars(s.text) >= 2 and s.confidence >= conf_cut]
        if not valid_sentences:
            st["sig"] = sig
            st["cfg"] = cur_cfg
            hud = _render_live_hud_html(
                "Scanning for Meetei Mayek…",
                locked=False,
                backend=self.translator.backend,
                show_translation=bool(show_translation),
                angle_deg=orient.angle_deg,
            )
            st["last_hud"] = hud
            return hud, (st.get("last_ar") if show_ar_preview else None), st

        # Lock detected angle for fast subsequent streaming frames
        st["angle_deg"] = orient.angle_deg

        if show_translation:
            # Avoid re-running MT if exact same Meetei Mayek text is still in view
            text_key = (target_lang, "||".join(s.text for s in valid_sentences))
            if st.get("text_key") == text_key and st.get("cached_translations"):
                sent_translations = st["cached_translations"]
            else:
                sent_translations = self.translator.translate([s.text for s in valid_sentences], target_lang=target_lang)
                st["text_key"] = text_key
                st["cached_translations"] = sent_translations

            for s, tr in zip(valid_sentences, sent_translations):
                s.translated_text = tr

        ar_out = None
        if show_ar_preview:
            if show_translation:
                valid_ids = {id(s) for s in valid_sentences}
                overlay_blocks = []
                for p in paragraphs:
                    p_sents = [s for s in p.sentences if id(s) in valid_ids and s.translated_text.strip()]
                    if not p_sents:
                        continue
                    overlay_blocks.append(
                        OverlayBlock(
                            union_box=p.union_box,
                            line_boxes=p.line_boxes,
                            source_text=" ".join(s.text for s in p_sents),
                            translated_text=" ".join(s.translated_text for s in p_sents),
                            confidence=sum(s.confidence for s in p_sents) / len(p_sents),
                        )
                    )
                ar_out = render_paragraph_overlay(work_oriented, overlay_blocks, target_lang=target_lang)
            else:
                ar_out = render_detection_boxes_overlay(work_oriented, boxes, draw_subtle_frame=True)
            st["last_ar"] = ar_out

        total_ms = (time.perf_counter() - t0) * 1000.0
        hud = _render_live_hud_html(
            "Live Text Locked" if show_translation else "Live OCR Locked",
            locked=True,
            sentences=valid_sentences,
            latency_ms=total_ms,
            backend=self.translator.backend,
            show_translation=bool(show_translation),
            angle_deg=orient.angle_deg,
        )
        st["sig"] = sig
        st["cfg"] = cur_cfg
        st["last_hud"] = hud
        return hud, (ar_out if show_ar_preview else None), st

    def run_baseline_comparison(self, image_np: Optional[np.ndarray], single_line: bool):
        if image_np is None:
            return _render_empty_html("Upload any Meetei Mayek photo to compare MayekFormer-2D v2 against EasyOCR and Tesseract.")
        orient = self.orient_image_and_detect(
            image_np,
            orientation_mode="auto",
            single_line_mode=single_line,
            probe_when_empty=True,
            fallback_full_image=True,
        )
        work_img = orient.image_rgb
        boxes = orient.boxes
        mf_texts, mf_confs, ms_line = self.recognize_crops(work_img, boxes, mode="ultra")
        _, sentences = group_lines_to_paragraphs_and_sentences(boxes, mf_texts, mf_confs)
        mf_joined = "\n".join(s.text for s in sentences if s.text) or "\n".join(t for t in mf_texts if t)

        try:
            reader = self._get_easyocr_baseline()
            eo_res = reader.readtext(work_img, detail=0)
            eo_joined = "\n".join(eo_res) if eo_res else "(empty / unreadable)"
        except Exception as exc:
            eo_joined = f"(EasyOCR unavailable: {exc})"

        tess_joined = "(Tesseract binary not installed)"
        if shutil.which("tesseract"):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                Image.fromarray(work_img).save(tf.name)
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
    rear_cam = _rear_webcam_options()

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

    img_cam_kwargs: Dict[str, Any] = {}
    if rear_cam is not None and "webcam_options" in inspect.signature(gr.Image.__init__).parameters:
        img_cam_kwargs["webcam_options"] = rear_cam

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f"""
            <header class="ml-header">
              <div class="ml-brand">
                <div class="ml-title-row">
                  <span class="ml-dot"></span>
                  <h1 class="ml-title">MayekLens</h1>
                </div>
                <div class="ml-sub">Script-Native Meetei Mayek 2D OCR &amp; Live Visual Translator · NIELIT Imphal</div>
              </div>
              <div class="ml-meta-badges">
                <span class="ml-badge ml-badge--accent">MayekFormer-2D · {params_m:.1f}M</span>
                <span class="ml-badge">{html.escape(gpu_short)}</span>
              </div>
            </header>
            """
        )

        orientation_choices = [
            ("Auto (Portrait & Landscape)", "auto"),
            ("Original (0°)", "0"),
            ("Rotate 90° CW", "90"),
            ("Rotate 180°", "180"),
            ("Rotate 270° CW", "270"),
        ]
        lang_choices = [
            ("English", "eng_Latn"),
            ("Bengali Script (Manipuri)", "mni_Beng"),
            ("Hindi", "hin_Deva"),
        ]

        with gr.Tabs():
            with gr.Tab("Photo"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=280):
                        gr.HTML('<div class="ml-eyebrow">Source Image</div>')
                        in_img = gr.Image(
                            show_label=False,
                            type="numpy",
                            sources=["upload", "webcam", "clipboard"],
                            elem_id="ml-photo-input",
                            elem_classes=["ml-image-frame"],
                            **img_cam_kwargs,
                        )
                        with gr.Row():
                            snap_btn = gr.Button("Open Camera", variant="secondary")
                            crop_btn = gr.Button("Crop Photo", variant="secondary")
                        snap_btn.click(fn=None, inputs=[], outputs=[], js=NATIVE_CAMERA_WITH_CROP_JS)
                        crop_btn.click(fn=None, inputs=[], outputs=[], js=OPEN_PHOTO_CROP_JS)

                        with gr.Accordion("Settings", open=False, elem_classes=["ml-settings"]):
                            show_trans = gr.Checkbox(
                                label="Show translation (uncheck for fast OCR-only)",
                                value=True,
                            )
                            with gr.Row():
                                tgt_lang = gr.Dropdown(
                                    choices=lang_choices,
                                    value="eng_Latn",
                                    label="Target Language",
                                )
                                orient_mode = gr.Dropdown(
                                    choices=orientation_choices,
                                    value="auto",
                                    label="Orientation",
                                )
                            dec_mode = gr.Radio(
                                choices=[("Ultra (2D Refine)", "ultra"), ("Fast (CTC)", "fast_ctc")],
                                value="ultra",
                                label="Decoder",
                            )
                            group_sents = gr.Checkbox(
                                label="Group multi-line sentences (॥ / ? / ! / gaps)",
                                value=True,
                            )
                            filter_noise = gr.Checkbox(
                                label="Filter non-Meetei UI/background noise",
                                value=True,
                            )
                            show_frames = gr.Checkbox(
                                label="Show subtle AR box borders",
                                value=True,
                            )
                            single_line = gr.Checkbox(
                                label="Single cropped line (bypass line detector)",
                                value=False,
                            )

                        run_btn = gr.Button("Translate In-Place", variant="primary", size="lg")

                    with gr.Column(scale=7, min_width=300):
                        gr.HTML('<div class="ml-eyebrow">In-Place AR Output</div>')
                        out_overlay = gr.Image(
                            show_label=False,
                            elem_classes=["ml-image-frame"],
                        )
                        out_stats = gr.HTML()
                        out_cards = gr.HTML(
                            _render_empty_html("Snap or upload a photo, crop the text area if needed, then tap Translate In-Place.")
                        )

                show_trans.change(
                    fn=lambda on: (
                        gr.update(value="Translate In-Place" if on else "Extract Meetei Mayek"),
                        gr.update(interactive=bool(on)),
                    ),
                    inputs=[show_trans],
                    outputs=[run_btn, tgt_lang],
                )

                run_btn.click(
                    fn=app.run_lens,
                    inputs=[
                        in_img,
                        tgt_lang,
                        dec_mode,
                        single_line,
                        show_trans,
                        orient_mode,
                        group_sents,
                        show_frames,
                        filter_noise,
                    ],
                    outputs=[out_overlay, out_cards, out_stats],
                )

            with gr.Tab("Live AR"):
                live_state = gr.State({})
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, min_width=280):
                        gr.HTML(
                            '<div class="ml-eyebrow">Google Lens-Style Full-Screen Camera</div>'
                            '<div class="ml-line-card" style="margin-bottom:10px;">'
                            '  <div class="ml-trans-text" style="color:var(--ml-ink);">'
                            '    Open a full-screen camera viewfinder, drag the 4 corners to expand or minimize your selection area, and tap <strong>Select text</strong> or <strong>Translate</strong> without closing the camera.'
                            '  </div>'
                            '</div>'
                        )
                        fs_lens_btn = gr.Button("Open Full-Screen Lens Camera", variant="primary", size="lg")
                        fs_lens_btn.click(fn=None, inputs=[], outputs=[], js=OPEN_FULLSCREEN_LENS_JS)

                        with gr.Accordion("Inline Auto-Scan Viewfinder & Settings", open=False, elem_classes=["ml-settings"]):
                            live_cam = gr.Image(
                                sources=["webcam"],
                                streaming=True,
                                type="numpy",
                                show_label=False,
                                elem_classes=["ml-image-frame", "ml-live-cam"],
                                **img_cam_kwargs,
                            )
                            live_show_trans = gr.Checkbox(
                                label="Show translation (uncheck for instant OCR-only)",
                                value=True,
                            )
                            with gr.Row():
                                live_lang = gr.Dropdown(
                                    choices=lang_choices,
                                    value="eng_Latn",
                                    label="Live Language",
                                )
                                live_orient = gr.Dropdown(
                                    choices=orientation_choices,
                                    value="auto",
                                    label="Orientation",
                                )
                            live_group_sents = gr.Checkbox(
                                label="Group multi-line sentences",
                                value=True,
                            )
                            live_show_ar = gr.Checkbox(
                                label="Render live AR snapshot",
                                value=False,
                            )
                            live_min_conf = gr.Slider(
                                minimum=0.30,
                                maximum=0.90,
                                value=0.45,
                                step=0.05,
                                label="Min recognition confidence",
                            )

                    with gr.Column(scale=6, min_width=280):
                        gr.HTML('<div class="ml-eyebrow">Latest Recognition Result</div>')
                        live_hud = gr.HTML(
                            _render_live_hud_html("Lens Ready", locked=False, backend=app.translator.backend)
                        )
                        live_ar_img = gr.Image(
                            show_label=False,
                            visible=False,
                            elem_classes=["ml-image-frame"],
                        )

                # Hidden mounted bridge connecting full-screen Lens JS overlay to MayekLensPoC
                with gr.Group(elem_classes=["ml-sr-bridge"]):
                    lens_payload = gr.Textbox(elem_id="ml-lens-payload", interactive=True, show_label=False)
                    lens_trigger = gr.Button("run", elem_id="ml-lens-trigger")
                    lens_result = gr.Textbox(elem_id="ml-lens-result", interactive=False, show_label=False)

                lens_trigger.click(
                    fn=app.run_lens_roi_json,
                    inputs=[lens_payload],
                    outputs=[lens_result, live_hud],
                    show_progress="hidden",
                )

                live_show_trans.change(
                    fn=lambda on: gr.update(interactive=bool(on)),
                    inputs=[live_show_trans],
                    outputs=[live_lang],
                )

                live_show_ar.change(
                    fn=lambda checked: gr.update(visible=bool(checked)),
                    inputs=[live_show_ar],
                    outputs=[live_ar_img],
                )

                live_cam.stream(
                    fn=app.run_live_frame,
                    inputs=[
                        live_cam,
                        live_lang,
                        live_show_ar,
                        live_state,
                        live_show_trans,
                        live_orient,
                        live_group_sents,
                        live_min_conf,
                    ],
                    outputs=[live_hud, live_ar_img, live_state],
                    time_limit=None,
                    stream_every=1.2,
                    show_progress="hidden",
                )

            with gr.Tab("Compare"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=280):
                        gr.HTML('<div class="ml-eyebrow">Test Photo</div>')
                        cmp_img = gr.Image(
                            show_label=False,
                            type="numpy",
                            sources=["upload", "webcam", "clipboard"],
                            elem_classes=["ml-image-frame"],
                            **img_cam_kwargs,
                        )
                        cmp_single = gr.Checkbox(label="Single cropped line", value=False)
                        cmp_btn = gr.Button("Run Side-by-Side Comparison", variant="primary", size="lg")
                    with gr.Column(scale=7, min_width=300):
                        gr.HTML('<div class="ml-eyebrow">Engine Output Comparison</div>')
                        cmp_out = gr.HTML(
                            _render_empty_html("Compare MayekFormer-2D v2 against EasyOCR and Tesseract on the same photo.")
                        )
                cmp_btn.click(fn=app.run_baseline_comparison, inputs=[cmp_img, cmp_single], outputs=[cmp_out])

            with gr.Tab("Sheet"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=260):
                        gr.HTML('<div class="ml-eyebrow">Filled A4 Sheet Photo</div>')
                        sheet_in = gr.Image(
                            show_label=False,
                            type="numpy",
                            sources=["upload", "webcam", "clipboard"],
                            elem_classes=["ml-image-frame"],
                            **img_cam_kwargs,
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
