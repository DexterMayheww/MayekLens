# Session Handoff — **MayekLens: Offline Google Lens-Style Meetei Mayek OCR App + Newspaper/MV Font Training**

**Last Updated:** 2026-12-02 (Phase 1 `v2.1` Trained `99.58%` + Phase 2 Offline Android APK `56.89 MB` Built & Saved to Drive!)  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Latest Verified Code:** Phase 1 `v2.1` (`99.58%` val acc), Mobile ONNX opset-17 INT8 (`99.43%` acc, `0.038%` CER delta), `39/39 pytest` passing, and `MayekLens-OCR-v2.1-arm64-v8a.apk` (`56.89 MB`) built & saved to Drive.

### Phase 1 & Phase 2 Completed Status (Ready to Sideload on Redmi Note 8 Pro!)
- **Phase 1 — `MayekFormer-2D v2.1` Trained & Verified (`99.58%` Val Char Acc):**
  - Generated **47,999 train / 3,000 val** multi-font lines (`NotoSansMeeteiMayek`, `Eeyek`, `RATHA99`/`RATHA` Hueiyen Lanpao, `rathayek` MV) -> archived `synth_phase1.tar` (`392.3 MB`) + `qa_contact_sheet_phase1.png` to Drive.
  - Warm-started 14 epochs from `week1_poc/best.pt` on Colab T4 (`--preset phase1_v21`):
    - **Epoch 14/14:** **`99.58%` Ultra / `99.56%` Fast-CTC** (`DiacER=0.50%`), saved to `/content/drive/MyDrive/MayekLens/checkpoints/phase1_v21/best.pt` (`262.45 MB`).
  - **Phase 0 vs. Phase 1 Per-Profile Benchmark (3,000 val lines):**
    - Overall: `70.10%` -> **`99.35%`** (`+29.25%`)
    - `newsprint`: `61.30%` -> **`98.77%`** (`+37.47%`)
    - `mv_subtitle`: `58.76%` -> **`99.23%`** (`+40.47%`)
    - `clean_print`: `90.19%` -> **`99.99%`** (`0.00%` DiacER)
- **Phase 2 — Mobile ONNX INT8 & Offline Google Lens Android APK (`56.89 MB`):**
  - `scripts/export_onnx_mobile.py` + `tests/test_onnx_export.py` (`39/39 pytest` passing): `100.0%` INT8 argmax parity across all 5 dynamic buckets (`128..768`), **`99.43%` ONNX INT8 Char Acc** vs `99.40%` PyTorch FP32 (`CER delta = 0.038%`).
  - Saved mobile ONNX bundle to `/content/drive/MyDrive/MayekLens/releases/mobile_onnx/`: `mayekformer_ctc_int8.onnx` (`30.31 MB`), `mayekformer_refine_int8.onnx` (`4.87 MB`), `dbnet_ppocrv4_int8.onnx` (`2.32 MB`), `vocab_mtei.json`.
  - Built signed release APK (`android_app/` via ephemeral `/content/work/android-sdk` + Gradle 8.9):
    - **`/content/drive/MyDrive/MayekLens/releases/MayekLens-OCR-v2.1-arm64-v8a.apk` (`56.89 MB`, strictly `['arm64-v8a']`, strictly offline OCR-only, zero `INTERNET` permission)**.
- **Immediate Next Steps (User Testing + Phase 3):**
  1. Download `MayekLens-OCR-v2.1-arm64-v8a.apk` from Google Drive (`MyDrive/MayekLens/releases/`) and sideload onto the **Redmi Note 8 Pro** -> test live camera reticle, freeze-frame, and bottom-left `Add photo` cropper on `clippings/Newspaper1.jpeg`, `Newspaper2.jpeg`, and `music1..6.png` completely offline!
  2. Optional: upload `clippings/` to Drive `MayekLens/clippings/` and run `scripts/benchmark_clippings.py` to log exact real-clipping scores for the NIELIT thesis report, then move to **Phase 3 (Handwriting Expansion)** once filled 56-char A4 sheets are ready.
- **Local Untracked Files (DO NOT commit blindly):** `clippings/`, `notebooks/updated_week1_hod_poc.ipynb`.

---

## 1. Mission for the Next Session (User's Direct Request)

Build two tightly connected deliverables — following the AI-paced roadmap in [docs/MOBILE_OCR_AND_TRAINING_ROADMAP.md](docs/MOBILE_OCR_AND_TRAINING_ROADMAP.md) (with full original `MayekFormer-2D` architecture & 56-char Unicode reference preserved in [docs/ARCHITECTURE_AND_PHASE0_BLUEPRINT.md](docs/ARCHITECTURE_AND_PHASE0_BLUEPRINT.md)):

### Priority A — Train `MayekFormer-2D v2.1` for Newspaper & Music-Video Fonts
- **Observed Problem:** The Phase 0 checkpoint (`best.pt`, `99.99%` val acc) reads default `NotoSansMeeteiMayek` / Google Sans text at **~100% accuracy**, including high *Nung* (`ꯪ`) diacritics (`ꯏꯪꯂꯤꯁ`), **but drops to `<10%` accuracy on Manipuri newspapers (*Poknapham*, *Sangai Express*, *Hueiyen Lanpao*) and Manipuri music video subtitles** whose fonts are not publicly downloadable online.
- **Root Cause:** [configs/synth_engine.yaml](configs/synth_engine.yaml) trained Phase 0 exclusively on 4 weights of `NotoSansMeeteiMayek` (`Regular/Medium/SemiBold/Bold`).
- **Required Training Upgrades (Colab Pro L4/T4, ~1–2 hrs GPU warm-started from `best.pt`):**
  1. **Multi-Font + Legacy-Font Rendering (`src/mayek_ocr/data/synth_printed.py` & `configs/synth_engine.yaml`):**
     - Add public Unicode Meetei Mayek fonts (`Eeyek Unicode` / `eeyek.ttf`, `Sanamahi`, `Nongin`, etc.).
     - Support **legacy ASCII-mapped Manipuri newspaper/video TTFs** placed in `/content/drive/MyDrive/MayekLens/custom_fonts/` via a configurable Unicode -> legacy keymap while keeping canonical `U+ABC0–U+ABFF` ground-truth labels.
  2. **Newspaper & Music-Video Synthetic Profiles (`synth_printed.py`):**
     - **Shape Generalization:** Random morphological erosion/dilation (thin newsprint vs. heavy display), horizontal/vertical stretch (`0.65×–1.35×` condensed newspaper columns vs. wide MV titles), italic shear (`±15°`), and **elastic TPS stroke warp** (forces invariance to unseen serif/calligraphic strokes).
     - **Newspaper Profile:** Halftone ink bleed, low-DPI grayscale/sepia paper grain, faint reverse-page bleed-through, column lines, uneven phone shadows.
     - **Music-Video Subtitle Profile:** Thick contrasting stroke outlines (`stroke_width=2–5 px`), hard/soft drop shadows, neon/colored/gradient fills, composited onto random busy photo/video backgrounds + compression artifacts.
  3. **One-Shot Glyph-Bank Synthesizer (`src/mayek_ocr/data/glyph_bank_synth.py`):**
     - Reuse the 56-glyph bank concept from [src/mayek_ocr/data/sheet_to_font.py](src/mayek_ocr/data/sheet_to_font.py) so cropping just **1 clean sample per glyph** from an unavailable newspaper/MV font lets us synthesize **10,000+ realistic training lines** in that exact typeface without owning the `.ttf`.
  4. **Real-Crop TSV Fine-Tuning (`src/mayek_ocr/training/train.py`):**
     - Add `--real-tsv /content/drive/MyDrive/MayekLens/real_crops/labels.tsv` (`rel_path\tunicode_text`) mixing **30% real cropped newspaper/MV lines** (even `300–800` lines!) with **70% multi-font synthetic replay**, using the existing GRL domain-adversarial head and warm-starting from `checkpoints/week1_poc/best.pt`.

### Priority B — Build Standalone Offline Android App ("MayekLens" — Google Lens Style, OCR-Only)
- **Target Device (STRICT CONSTRAINTS):** **Redmi Note 8 Pro** (`MediaTek Helio G90T` ARM64, `6 GB RAM`, `64 GB` storage with **`~1 GB` free space left**).
- **Strictly OCR-Only (NO Translation):**
  - Do **NOT** include translation UI or bundle `IndicTrans2` / `NLLB-200` weights. Keep the app fast, 100% offline, and ultra-compact (**target `<= 65–80 MB` `arm64-v8a` APK**).
- **Google Lens-Style UX Requirements (Kotlin + Jetpack Compose + Material 3 + CameraX):**
  1. **Launches directly into a full-screen live rear-camera viewfinder** (`100%` edge-to-edge, native dark mode, zero clutter).
  2. **Expandable / Minimizable 4-Corner Selection Area (`╭ ╮ ╰ ╯`):** Smooth 60fps touch drag on corners to expand/minimize, drag interior to move, dimmed outer scrim, plus pinch-to-zoom and torch/flash toggle.
  3. **Floating `Select text` Pill Button right below the selection area:**
     - Runs on-device OCR strictly on the cropped ROI inside the selection area.
     - Slides up a clean frosted **Bottom Sheet** with selectable Meetei Mayek text (bundled `NotoSansMeeteiMayek` font), one-tap **Copy**, **Share**, **Select All**, confidence & detected rotation badge (`↻ 90°`), and optional per-sentence breakdown — **without ever closing the camera**.
  4. **Small Bottom-Left `Add photo` Button (just like Google Lens!):**
     - Small circular gallery button anchored at bottom-left of the camera screen (matching Google Lens ergonomics).
     - Opens system photo picker -> **immediately opens the interactive 4-corner Photo Crop screen** (`Rotate 90°`, `Reset`, `Full Photo`, `Select text`) -> shows selectable Meetei Mayek text & optional visual detection-box preview.
  5. **Useful Extra Features (tucked cleanly into a compact Settings sheet `⚙` & camera chrome):**
     - Portrait & Landscape **`0°/90°/180°/270°` Auto-Orientation** + manual override (`Auto / 0° / 90° / 180° / 270°`).
     - **Meiteilon Sentence / Paragraph Grouping** toggle (splits only on Cheikhei `॥`, danda `।`/`॥`, `?`, `!`, non-decimal `.`, and paragraph gaps — or raw line-by-line).
     - **Non-Meetei UI/Background Noise Filter** toggle (ported from `filter_meetei_noise_lines`).
     - **Decoder toggle** (`Fast CTC` vs. `Ultra Refine`), **Freeze-frame / Shutter** mode (freeze camera to adjust crop handles calmly), **Flash/Torch**, and **OCR History (recent scans)** if lightweight.
- **On-Device ML Stack (`onnxruntime-android`, `arm64-v8a` only):**
  - Export `MayekFormer-2D` (`v2.1` or current `best.pt` while `v2.1` trains!) to **ONNX opset 17 + Dynamic `INT8` Quantization** (`~24 MB`, dynamic width buckets `[128, 256, 384, 512, 768]`, `H=64`).
  - Bundle **PP-OCRv4 Mobile DBNet (`INT8` ONNX, `~4 MB`)** as the lightweight on-device line detector, keeping the proven **`pad_top = max(7, int(line_h * 0.26))`** headroom so high *Nung* (`ꯪ`) diacritics are never clipped.
  - **Build the APK on Google Colab (`/content/work/android-sdk`) or GitHub Actions — NEVER install multi-GB Android Studio/SDK onto the local `C:` drive!** Output the signed `arm64-v8a` `.apk` to `/content/drive/MyDrive/MayekLens/releases/` for easy download & sideload onto the Redmi Note 8 Pro.

---

## 2. Locked System Constraints & Gotchas

1. **Local Windows `C:` Drive (`~16 GB` free):**
   - Keep `c:\Users\Renn\Documents\Projects\AI\` strictly lightweight (`<5 MB` code/configs/tests/tiny assets). Local Python (`C:\Python314`) intentionally has NO `pytest`/PyTorch/OpenCV. Run `py_compile` + pure-Python checks locally; run `pytest`, training, ONNX export, and Android Gradle builds on Colab.
2. **Colab Pro Account & Storage:**
   - Account: **`authuser=3`** (Tesla T4 / L4 / A100).
   - Persistent Drive: `/content/drive/MyDrive/MayekLens/`
   - Ephemeral fast NVMe: `/content/work/`
3. **Colab MCP (`colab-mcp`) Caveats:**
   - `open_colab_browser_connection` has a 60s paste timeout into `authuser=3` (*Command Palette → Connect to a local Colab MCP server*). If it times out, ask the user to restart `colab-mcp` in Antigravity MCP Servers panel.
   - `colab-mcp` has a `1 MB` WebSocket frame limit — never call `get_cells(includeOutputs=True)` on cells with large inline PNG outputs.
   - If using `IndicTrans2` in any web demo notebook, keep `transformers>=4.46.0,<5.0.0` (`4.57.6`) and never print/commit `HF_TOKEN`.

---

## 3. What Is Already Built, Verified & Pushed (`origin/main` @ `01d39f8`)

All **31/31 unit tests (`pytest /content/MayekLens/tests -v`)** pass on Colab T4 (`4.86s`):

| Component | Key Files | Verified Status |
| :--- | :--- | :--- |
| **Canonical Grammar** | `configs/vocab_mtei.yaml`, `src/mayek_ocr/unicode_grammar.py`, `tests/test_unicode_grammar.py` | **PASSED** (56 native chars, lossless 3-slot factorization, orthotactic validator/repairer) |
| **MayekFormer-2D v2** | `src/mayek_ocr/models/{tps_rectifier,backbone_2d,triband_fusion,heads,mayekformer}.py`, `tests/test_mayekformer_shapes.py` | **PASSED** (`21.8M` params, `H=64 -> H'=4` IBN stem, 6× `MayekAxialMixer`, Soft-Band Router, TriBand Cross-Gating, Fast CTC + `OrthoRefine-2D`, Zero-Init TPS, train-only GRL) |
| **Postprocessing & Noise Filter** | `src/mayek_ocr/postprocess.py`, `tests/test_postprocess.py` | **PASSED** (same-row merging, spatial paragraph clustering, Meiteilon sentence segmentation on `॥`/`।`/`?`/`!`/`.`/gaps, `filter_meetei_noise_lines` dropping browser/UI digit hallucinations) |
| **Auto-Orientation** | `src/mayek_ocr/orientation.py`, `tests/test_orientation.py` | **PASSED** (`0°/90°/180°/270°` detection via box aspect ratio + Fast-CTC confidence & Meetei letter-purity `U+ABC0–U+ABEF` + zero-CRAFT `180°` box mirroring — verified end-to-end on Colab T4!) |
| **56-Char Sheet Engine** | `src/mayek_ocr/data/sheet_layout.py`, `scripts/generate_font_sheet.py`, `src/mayek_ocr/data/sheet_to_font.py`, `assets/MayekLens_56Char_Handwriting_Sheet_A4.pdf` | **PASSED** (`4/4` ArUco rectification + coral/B&W guide removal) |
| **OCR Data Engine & Trainer** | `src/mayek_ocr/data/{corpus_builder,synth_printed,dataset}.py`, `src/mayek_ocr/training/{losses,decode,train}.py`, `configs/{synth_engine,mayekformer_2d}.yaml` | **PASSED** (Phase 0 `week1_poc`: 12 epochs T4 FP16 -> `99.99%` val Char Acc on Noto Sans; **needs Phase 1 newspaper/MV font upgrades next**) |
| **Gradio Web Prototype** | `demo/{hod_poc_app,lens_ui,overlay_renderer}.py`, `notebooks/week1_hod_poc.ipynb` | **PASSED** (Mobile-first dark/light UI, interactive touch Photo Cropper, full-screen Google Lens web camera with 4-corner resize & `Select text`/`Translate`, `pad_top=0.26*h` fixing `ꯏꯪꯂꯤꯁ`) |

### Persisted Google Drive Artifacts (`/content/drive/MyDrive/MayekLens/`)
- `checkpoints/week1_poc/best.pt` (`250.29 MB` — Epoch 12, `99.99%` val acc on Noto Sans; use as warm-start for Phase 1 `v2.1` AND for immediate ONNX prototype export!)
- `checkpoints/week1_poc/last.pt` (`250.29 MB`), `history.json`
- `synth_week1.tar` (`256.89 MB` — archived Phase 0 26K train + 2K val dataset)
- `qa_contact_sheet_week1.png`

---

## 4. Suggested First Steps for the Incoming Session

1. **Ask the user 1 quick clarifying question if needed** (e.g., whether they want to share 5–10 newspaper/music-video screenshots right away so we can extract a real validation benchmark & glyph samples, or start straight with the synthetic multi-font/MV/newspaper training upgrade + ONNX export + Android app scaffold in parallel).
2. **Phase 1 (Model v2.1):** Upgrade `synth_printed.py` + `synth_engine.yaml` + `glyph_bank_synth.py` + `train.py --real-tsv`, generate a contact sheet on Colab to visually QA newspaper & music-video subtitle samples, and warm-start fine-tuning from `best.pt` on Colab Pro L4/T4.
3. **Phase 2 (Offline Android App):**
   - Write `scripts/export_onnx_mobile.py` to export `MayekFormer-2D` -> `mayekformer_int8.onnx` (`~24 MB`) and verify PyTorch vs. ONNX INT8 parity on Colab.
   - Scaffold `android_app/` (Kotlin + Jetpack Compose + CameraX + `onnxruntime-android`, strictly OCR-only, Google Lens full-screen camera + resizable 4-corner selection area + `Select text` + small bottom-left `Add photo` gallery button with interactive cropper + Settings drawer).
   - Build `MayekLens-OCR-arm64-v8a.apk` (`<= 80 MB`) on Colab via `notebooks/build_android_apk.ipynb` and save it to `/content/drive/MyDrive/MayekLens/releases/` for sideloading onto the user's Redmi Note 8 Pro.
