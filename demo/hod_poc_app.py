"""MayekLens — Week-1 HoD Institutional Approval Live PoC Web App (Colab T4/L4).

Avant-garde minimalist Gradio interface showcasing:
  Tab 1: Live Photo Lens PoC (CRAFT script-agnostic line detection -> MayekFormer-2D v2 ->
         IndicTrans2 / Aksharamukha / NLLB fallback -> In-Place AR Translation Overlay).
  Tab 2: Why Existing OCR Fails (Side-by-side MayekFormer-2D v2 vs. EasyOCR & Tesseract).
  Tab 3: Live 56-Char Handwriting Sheet Extractor (ArUco rectification + coral/B&W guide removal).

Usage on Colab Pro (T4 recommended during pitch to minimize CU burn):
    python demo/hod_poc_app.py --checkpoint /content/drive/MyDrive/MayekLens/checkpoints/week1_poc/best.pt --share
"""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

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

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #fafafa;
  --surface: #ffffff;
  --ink: #111318;
  --muted: #5a6270;
  --hairline: #e5e7eb;
  --accent: #0f766e;
  --accent-soft: #f0fdfa;
}

body, .gradio-container {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  background: var(--bg) !important;
  color: var(--ink) !important;
  max-width: 1180px !important;
  margin: 0 auto !important;
}

.ml-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  border-bottom: 1px solid var(--hairline);
  padding: 20px 0 14px 0;
  margin-bottom: 18px;
}
.ml-title {
  font-size: 1.55rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--ink);
  margin: 0;
}
.ml-sub {
  font-size: 0.85rem;
  color: var(--muted);
  margin-top: 4px;
}
.ml-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  color: var(--accent);
  background: var(--accent-soft);
  border: 1px solid #99f6e4;
  padding: 4px 10px;
  border-radius: 999px;
}
button.primary {
  background: #111318 !important;
  color: #ffffff !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  border: none !important;
}
button.primary:hover {
  background: #0f766e !important;
}
"""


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

            # Script-agnostic CRAFT text-line detector only (no language charlist needed)
            self._craft_reader = easyocr.Reader(
                ["en"], recognizer=False, gpu=torch.cuda.is_available(), verbose=False
            )
        return self._craft_reader

    def _get_easyocr_baseline(self):
        if self._easyocr_mni is None:
            import easyocr  # type: ignore

            # EasyOCR's PyPI wheel omits mni_char.txt; Bengali+English is its closest available baseline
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
                pad_x = max(4, int((y1 - y0) * 0.12))
                pad_y = max(4, int((y1 - y0) * 0.16))
                bx0, by0 = max(0, int(x0) - pad_x), max(0, int(y0) - pad_y)
                bx1, by1 = min(w, int(x1) + pad_x), min(h, int(y1) + pad_y)
                if bx1 - bx0 >= 16 and by1 - by0 >= 12:
                    boxes.append((bx0, by0, bx1, by1))
            for poly in free_list[0]:
                pts = np.array(poly, dtype=np.int32)
                bx0, by0 = max(0, int(pts[:, 0].min()) - 4), max(0, int(pts[:, 1].min()) - 4)
                bx1, by1 = min(w, int(pts[:, 0].max()) + 4), min(h, int(pts[:, 1].max()) + 4)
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
            return None, "Upload a Meetei Mayek textbook, newspaper, or signboard photo.", ""
        boxes = self.detect_lines(image_np, single_line_mode=single_line)
        src_texts, confs, ms_line = self.recognize_crops(image_np, boxes, mode=decode_mode)
        translations = self.translator.translate(src_texts, target_lang=target_lang)

        overlay_items = [
            OverlayBox(box=b, source_text=s, translated_text=t, confidence=c)
            for b, s, t, c in zip(boxes, src_texts, translations, confs)
        ]
        overlay_img = render_ar_overlay(image_np, overlay_items, target_lang=target_lang)

        md_rows = ["| # | Extracted Meetei Mayek (`mni_Mtei`) | Translation | Conf |", "| :- | :--- | :--- | :-: |"]
        for i, (s, t, c) in enumerate(zip(src_texts, translations, confs), start=1):
            md_rows.append(f"| {i} | `{s or '—'}` | {t or '—'} | {c*100:.0f}% |")
        stats = (
            f"**Lines Detected:** {len(boxes)} &nbsp;·&nbsp; "
            f"**MayekFormer-2D ({decode_mode}):** `{ms_line:.1f} ms/line` &nbsp;·&nbsp; "
            f"**MT Backend:** `{self.translator.backend}`"
        )
        return overlay_img, "\n".join(md_rows), stats

    def run_baseline_comparison(self, image_np: Optional[np.ndarray], single_line: bool):
        if image_np is None:
            return "Upload a Meetei Mayek photo to compare engines."
        boxes = self.detect_lines(image_np, single_line_mode=single_line)
        mf_texts, _, ms_line = self.recognize_crops(image_np, boxes, mode="ultra")
        mf_joined = "\n".join(t for t in mf_texts if t)

        # EasyOCR baseline ('mni' charlist missing in PyPI wheel; Bengali+English closest baseline)
        try:
            reader = self._get_easyocr_baseline()
            eo_res = reader.readtext(image_np, detail=0)
            eo_joined = "\n".join(eo_res) if eo_res else "(empty / unreadable)"
        except Exception as exc:
            eo_joined = f"(EasyOCR unavailable: {exc})"

        # Tesseract comparison (if installed on Colab)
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

        return (
            f"### 1. MayekFormer-2D v2 (Ours — Native `mni_Mtei`, `{ms_line:.1f} ms/line`)\n"
            f"```text\n{mf_joined or '(no text detected)'}\n```\n\n"
            f"### 2. EasyOCR (`['bn', 'en']` — No Native `mni_Mtei`; `'mni'` Missing Charlist)\n"
            f"```text\n{eo_joined}\n```\n\n"
            f"### 3. Tesseract OCR (Default / No Native Wild Scene `mni_Mtei`)\n"
            f"```text\n{tess_joined}\n```"
        )

    def run_sheet_extractor(self, sheet_np: Optional[np.ndarray]):
        if sheet_np is None:
            return None, None, "Upload a phone photo of a filled 56-Char MayekLens A4 sheet."
        try:
            bgr = cv2.cvtColor(sheet_np, cv2.COLOR_RGB2BGR)
            res = extract_sheet_glyphs(bgr, dpi=220, glyph_size=112)
            rect_rgb = cv2.cvtColor(res.rectified_a4, cv2.COLOR_BGR2RGB)
            status = (
                f"**ArUco Markers Detected:** `{res.markers_found}/4` &nbsp;·&nbsp; "
                f"**Non-Empty Handwritten Glyphs Extracted:** `{res.filled_count}/56` &nbsp;·&nbsp; "
                f"**Coral/B&W Guide Removal:** Active"
            )
            return res.contact_sheet, rect_rgb, status
        except Exception as exc:
            return None, None, f"**Extraction Notice:** {exc}"


def build_ui(app: MayekLensPoC) -> gr.Blocks:
    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    params_m = app.model.count_parameters()["total"] / 1e6

    blocks_kwargs = {"title": "MayekLens — NIELIT Imphal R&D PoC"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f"""
            <div class="ml-header">
              <div>
                <div class="ml-title">MayekLens</div>
                <div class="ml-sub">Script-Native Meetei Mayek 2D OCR &amp; In-Place Visual Translator · NIELIT Imphal PoC</div>
              </div>
              <div class="ml-pill">MayekFormer-2D v2 ({params_m:.1f}M) · {gpu_label}</div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("1 · Live Photo Lens"):
                with gr.Row():
                    with gr.Column(scale=5):
                        in_img = gr.Image(label="Upload or Snap Meetei Mayek Photo", type="numpy")
                        with gr.Row():
                            tgt_lang = gr.Dropdown(
                                choices=[
                                    ("English", "eng_Latn"),
                                    ("Bengali Script (Manipuri)", "mni_Beng"),
                                    ("Hindi", "hin_Deva"),
                                ],
                                value="eng_Latn",
                                label="Overlay Language",
                            )
                            dec_mode = gr.Radio(
                                choices=[("Ultra (OrthoRefine-2D)", "ultra"), ("Live Fast (CTC)", "fast_ctc")],
                                value="ultra",
                                label="Decoder Mode",
                            )
                        single_line = gr.Checkbox(label="Single cropped text line (skip CRAFT line detector)", value=False)
                        run_btn = gr.Button("Translate In-Place", variant="primary")

                    with gr.Column(scale=7):
                        out_overlay = gr.Image(label="In-Place AR Translation Overlay")
                        out_stats = gr.Markdown()
                        out_table = gr.Markdown()

                run_btn.click(
                    fn=app.run_lens,
                    inputs=[in_img, tgt_lang, dec_mode, single_line],
                    outputs=[out_overlay, out_table, out_stats],
                )

            with gr.Tab("2 · Why Existing OCR Fails"):
                with gr.Row():
                    with gr.Column(scale=5):
                        cmp_img = gr.Image(label="Test Photo (Textbook / Newspaper / Signboard)", type="numpy")
                        cmp_single = gr.Checkbox(label="Single cropped line", value=False)
                        cmp_btn = gr.Button("Run Side-by-Side Comparison", variant="primary")
                    with gr.Column(scale=7):
                        cmp_out = gr.Markdown("Upload any Meetei Mayek photo to compare **MayekFormer-2D v2** against **EasyOCR** & **Tesseract**.")
                cmp_btn.click(fn=app.run_baseline_comparison, inputs=[cmp_img, cmp_single], outputs=[cmp_out])

            with gr.Tab("3 · 56-Char Sheet Extractor"):
                with gr.Row():
                    with gr.Column(scale=4):
                        sheet_in = gr.Image(label="Phone Photo of Filled A4 Sheet", type="numpy")
                        sheet_btn = gr.Button("Rectify & Extract All 56 Glyphs", variant="primary")
                        sheet_status = gr.Markdown()
                    with gr.Column(scale=8):
                        with gr.Row():
                            contact_out = gr.Image(label="Extracted 7×8 Glyph Contact Sheet")
                            rect_out = gr.Image(label="ArUco-Rectified A4 Canvas")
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
    launch_kwargs = {
        "server_name": "0.0.0.0",
        "server_port": port,
        "share": share,
        "prevent_thread_lock": prevent_thread_lock,
    }
    if "css" not in inspect.signature(gr.Blocks.__init__).parameters and "css" in inspect.signature(demo.launch).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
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
