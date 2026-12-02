# Mobile OCR & Font Generalization Roadmap — **MayekLens / MayekFormer-2D v2.1+**

> [!NOTE]
> **Related Technical Blueprint:** For the full first-principles `MayekFormer-2D` architecture specification, 56-character Meetei Mayek Unicode tables (`U+ABC0–U+ABFF`), Mermaid architecture diagram, loss equations, and 3-stage handwriting/EMA pipeline (for NIELIT Imphal B.Tech thesis documentation), see [ARCHITECTURE_AND_PHASE0_BLUEPRINT.md](ARCHITECTURE_AND_PHASE0_BLUEPRINT.md).

## Goal Description

Build Manipur's strongest open, **offline-capable Meetei Mayek (`U+ABC0–U+ABFF`) OCR engine and Google Lens-style Android app** for a solo NIELIT Imphal B.Tech Final-Year Project:
- **Printed digital/textbook text:** `>=97%` Character Accuracy
- **Newspapers (*Poknapham*, *Sangai Express*, *Hueiyen Lanpao*) & Manipuri Music Video subtitles (unseen display/serif/outlined fonts):** `>=88–95%` Character Accuracy
- **Unseen legible handwriting (Phase 3):** `>=90%` Character Accuracy
- **Standalone Offline Android App (Redmi Note 8 Pro — Helio G90T, 6 GB RAM, ~1 GB free storage):** Pure **OCR-only** Google Lens-style full-screen camera app (`<= 80 MB` APK, zero bundled MT weights), with expandable/minimizable selection area, `Select text`, small bottom-left `Add photo` gallery button with interactive cropper, portrait/landscape auto-orientation, sentence grouping, and one-tap Copy/Share.

---

## Locked Project Constraints (CRITICAL)

1. **Local Windows `C:` Drive Space (`~16 GB` free):**
   - Keep `c:\Users\Renn\Documents\Projects\AI\` strictly lightweight (`<5 MB` code/configs/tests/tiny assets).
   - **NEVER** download datasets, install heavy CUDA PyTorch, install full multi-GB Android Studio/SDK images, or store model checkpoints on `C:`.
   - Run **all training, ONNX export/quantization, and Android Gradle APK builds** on **Google Colab Pro** (`/content/work/` fast NVMe scratch + `/content/drive/MyDrive/MayekLens/` persistent storage on `authuser=3`) or GitHub Actions, then download only the final compact `.apk` (`~65–80 MB`).
2. **Target Phone Hardware Constraint (Redmi Note 8 Pro 6/64, ~1 GB Free Storage):**
   - **Strictly OCR-only on-device** — do **NOT** bundle `IndicTrans2` (`~220–420 MB`) or `NLLB-200` (`~600 MB+`) in the Android APK.
   - Use **ONNX Runtime (`onnxruntime-android`)** with **`INT8` quantized `MayekFormer-2D` (`~24 MB`)** + **PP-OCRv4 Mobile DBNet (`INT8` ONNX, `~4 MB`)** so total installed APK stays around **`65–80 MB`** and runs smoothly in `~250 MB` RAM (`~150–350 ms/line` on Helio G90T).

---

## AI-Paced Execution Roadmap (Realistic Agent Sessions + GPU Wall-Clock)

*Updated to reflect actual AI-assisted engineering velocity (Phase 0 / former "Week 1" was completed end-to-end in a single afternoon) rather than slow manual timelines:*

| Phase | Est. Effort (AI Sessions + GPU Time) | Status | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 0: Core Engine & Web PoC** | **Done** (~4 hrs total) | **COMPLETE (`01d39f8`)** | Canonical 56-char Unicode grammar + 3-slot factorization, 56-char ArUco A4 handwriting sheet + extractor, `MayekFormer-2D v2` (21.8M params), 26K synthetic dataset, Epoch-12 T4 checkpoint (`99.99%` val acc on Noto), live Colab Gradio PoC with auto-orientation (`0°/90°/180°/270°`), Meiteilon sentence grouping, noise filter, touch cropper, full-screen Lens web prototype, `31/31 pytest` passing. |
| **Phase 1: Newspaper & Music-Video Font Generalization (`v2.1`)** | **1 session** (~2 hrs code + ~1.5–2.5 hrs Colab L4/T4 GPU) | **NEXT (Priority #1)** | Multi-font + legacy-font synthetic engine (`Eeyek Unicode`, legacy ASCII-mapped Manipuri fonts, newspaper halftone/condensed/serif-warp profile, MV outlined/glow/video-background subtitle profile), 1-shot glyph-bank composer for unavailable fonts, real-crop TSV fine-tuning pipeline (`300–800` real newspaper/MV crops + 70% synthetic replay + GRL), verified `>=85–95%` accuracy on real newspaper & MV test screenshots. |
| **Phase 2: Offline Google Lens Android OCR App** | **1–2 sessions** (~3–4 hrs code + Colab Gradle build) | **NEXT (Priority #2)** | ONNX export + `INT8` quantization of `MayekFormer-2D v2.1` (`~24 MB`) + `DBNet INT8` (`~4 MB`); native Kotlin + Jetpack Compose + CameraX Android app (`android_app/`) launching straight into full-screen Lens camera with 4-corner resizable selection box, `Select text` pill, small bottom-left `Add photo` gallery button + interactive cropper, `0°/90°/180°/270°` orientation, sentence grouping, noise filter, Settings drawer, and Copy/Share bottom sheet (`<=80 MB` APK built on Colab). |
| **Phase 3: Handwriting Expansion & Thesis/Paper Polish** | **1–2 sessions** + user's physical sheet collection | **LATER** | Collect 30+ filled A4 handwriting sheets via `sheet_to_font.py` + real notebook crops, run Stage 2 fine-tuning + Stage 3 Dual-Head EMA semi-supervised self-training, CRNN/SVTR baseline ablation tables, NIELIT Imphal thesis report & optional Phase-2 cloud MT toggle. |

---

## Phase 1 Technical Spec: Newspaper & Music-Video Font Training (`MayekFormer-2D v2.1`)

### Root Cause of Current `<10%` Failure on Newspapers & Music Videos
- [../configs/synth_engine.yaml](../configs/synth_engine.yaml) trained Phase 0 solely on 4 weights of a single geometric sans-serif typeface (`NotoSansMeeteiMayek`: Regular, Medium, SemiBold, Bold).
- Real Manipuri newspapers (*Poknapham*, *Sangai Express*, *Hueiyen Lanpao*) and music videos use calligraphic/serif/condensed fonts (often legacy ASCII-mapped TTFs from PageMaker/CorelDraw/Premiere Pro that aren't publicly downloadable as Unicode TTFs) plus thick text outlines, drop shadows, and busy photo/video backgrounds.

### 4-Prong Solution (Works Even When Fonts Cannot Be Downloaded)
1. **Expand Public Unicode + Legacy Font Pool (`configs/synth_engine.yaml` + `src/mayek_ocr/data/synth_printed.py`):**
   - Add public Unicode Meetei Mayek TTFs (`Eeyek Unicode` / `eeyek.ttf`, `NotoSerif`/variants if available, `Sanamahi`/`Nongin`, etc.).
   - Add an optional **legacy-font rendering adapter** in `synth_printed.py`: for any legacy ASCII-mapped Manipuri `.ttf` supplied in Drive (`/MyDrive/MayekLens/custom_fonts/`), render via a configurable Unicode -> legacy keymap while keeping canonical `U+ABC0–U+ABFF` Unicode ground-truth labels.
2. **Aggressive Shape, Newspaper & Music-Video Profiles (`src/mayek_ocr/data/synth_printed.py`):**
   - **Universal Shape Generalization:** Random morphological erosion/dilation (hairline newsprint vs. heavy display), horizontal/vertical aspect stretch (`0.65×–1.35×`), italic shear (`-15°..+15°`), and **elastic TPS stroke warp** (forces invariance to unseen serif/calligraphic curves).
   - **Newspaper Profile (`newsprint`):** Condensed narrow columns, halftone ink bleed/speckle, low-DPI grayscale/sepia paper, faint reverse-page bleed-through, uneven mobile camera shadows, and column border lines.
   - **Music-Video Subtitle Profile (`mv_subtitle`):** Thick contrasting stroke outlines (`stroke_width=2–5 px`), hard/soft drop shadows, neon/colored/gradient fills, composited over random high-contrast photo/frame crops and JPEG/H.264 compression artifacts.
3. **One-Shot Glyph-Bank Composer for Unavailable Fonts (`src/mayek_ocr/data/glyph_bank_synth.py`):**
   - Reuse the 56-glyph extraction architecture from [../src/mayek_ocr/data/sheet_to_font.py](../src/mayek_ocr/data/sheet_to_font.py): allow dropping 1 cropped sample per glyph (from a newspaper PDF or MV screenshot, or traced on the 56-char A4 sheet) into `/MyDrive/MayekLens/glyph_banks/<style_name>/` and synthesizing **10,000+ realistic lines** in that exact unavailable font style.
4. **Real-Crop TSV Fine-Tuning + GRL Domain Adaptation (`src/mayek_ocr/training/train.py`):**
   - Add a lightweight real-crop loader (`--real-tsv /content/drive/MyDrive/MayekLens/real_crops/labels.tsv`, format `rel_img_path\tunicode_text`) mixing **30% real newspaper/MV line crops** (even `300–800` labeled crops!) with **70% multi-font synthetic replay**, with the existing GRL domain-adversarial head active (`domain_id`: synthetic vs. real newspaper/MV).
   - Warm-start directly from `/content/drive/MyDrive/MayekLens/checkpoints/week1_poc/best.pt` so convergence takes **`~45–90 min`** on Colab L4/T4 instead of training from scratch.

---

## Phase 2 Technical Spec: Standalone Offline Google Lens Android OCR App (`android_app/`)

### Model Export & Optimization (`scripts/export_onnx_mobile.py`)
1. Export `MayekFormer-2D v2.1` (`fast_ctc` primary encoder+CTC head, plus optional `ultra_refine` / `OrthoRefine-2D` head if latency/size fits budget) to **ONNX opset 17** with dynamic width axes (`W in {128, 256, 384, 512, 768}`, `H=64`).
2. Apply **ONNX Runtime Dynamic `INT8` Quantization** -> verify `<= 28 MB` size and `< 0.5%` CER delta vs. PyTorch FP16 on validation + newspaper/MV test set.
3. Bundle **PP-OCRv4 Mobile DBNet (`INT8` ONNX, `~4 MB`)** for fast on-device text-line detection (applying the proven `pad_top = max(7, int(line_h * 0.26))` headroom so high *Nung* `ꯪ` diacritics are never clipped).
4. Port pure-logic postprocessing to Kotlin (`OrientationDetector.kt`, `MeeteiPostprocessor.kt`):
   - `0°/90°/180°/270°` auto-orientation (DBNet box aspect ratio + Fast-CTC confidence & Meetei letter-purity scoring + zero-detector `180°` box mirroring).
   - `filterMeeteiNoiseLines` (drops UI/toolbar digit hallucinations).
   - Spatial paragraph clustering & Meiteilon sentence segmentation (`॥`, `।`, `?`, `!`, non-decimal `.`, paragraph gaps).

### Native Android App UX (Google Lens-Style, Strictly OCR-Only, Zero Translation)
- **Stack:** Kotlin + Jetpack Compose + Material 3 (custom Obsidian Dark / Alabaster Light tokens, zero generic template feel) + **CameraX** + **`onnxruntime-android`**.
- **Main Screen (Launches directly into Full-Screen Rear Camera Viewfinder):**
  - **Top chrome bar:** Torch/Flash toggle (`⚡`), compact `MayekLens` badge, and **Settings (`⚙`)** button (opens compact bottom drawer: Orientation `Auto/0°/90°/180°/270°`, Group multi-line sentences toggle, Filter non-Meetei noise toggle, Decoder mode `Fast CTC / Ultra`, Show detected boxes toggle).
  - **Center Interactive Reticle:** Rounded white/teal 4-corner Google Lens selection box (`╭ ╮ ╰ ╯`) with dimmed outer scrim; drag any corner to expand/minimize, drag interior to move, pinch-to-zoom camera.
  - **Floating Action Pill directly below selection box:**
    - **`Select text`** (crisp pill button with text-select icon — captures ONLY the selected ROI from CameraX at high resolution, runs DBNet + Auto-Orientation + `MayekFormer-2D INT8`, and slides up a frosted **Results Bottom Sheet** with selectable Meetei Mayek text in bundled `NotoSansMeeteiMayek`, 1-tap **Copy**, **Share**, confidence/orientation chips, and optional per-sentence cards — **camera never closes!**).
  - **Bottom Bar (Google Lens ergonomics):**
    - **Small circular gallery button (`Add photo`) in the bottom-left** (showing a clean gallery icon / recent photo thumbnail, just like Google Lens!).
    - Tapping `Add photo` opens Android's system Photo Picker -> **immediately opens the interactive 4-corner Photo Crop screen** (`Rotate 90°`, `Reset`, `Full Photo`, `Select text`) -> displays the exact same selectable Meetei Mayek results sheet with optional visual bounding-box highlight preview.
    - Center circular shutter/capture button (optional freeze-frame mode where detected Meetei Mayek regions highlight on the frozen frame so user can drag corners to re-select or tap `Select text`!).
- **Colab APK Build Pipeline (`notebooks/build_android_apk.ipynb`):**
  - Installs lightweight Android command-line tools (`cmdline-tools`, `platform-tools`, `build-tools;34.0.0`, `platforms;android-34`) into Colab's ephemeral `/content/work/android-sdk`, runs `./gradlew assembleRelease` (or `assembleDebug` signed), and saves `MayekLens-OCR-arm64-v8a.apk` (`~65–80 MB`, ABI-split strictly to `arm64-v8a` for Redmi Note 8 Pro so zero wasted x86/armeabi binaries!) directly to `/content/drive/MyDrive/MayekLens/releases/`.

---

## Verification Gates

1. **Unit Tests (`pytest tests/ -v` on Colab):** All existing 31 tests + new tests for newspaper/MV augmentations, legacy font mapper, glyph-bank synthesizer, and ONNX parity (`PyTorch vs. ONNX INT8` CER diff `< 0.5%`).
2. **Real-World Newspaper & MV Benchmark:** Test `MayekFormer-2D v2.1` on 10+ real newspaper clippings & music video screenshots — verify jump from `<10%` to `>=85%+` accuracy without regressing Noto Sans (`>=98%`).
3. **Redmi Note 8 Pro Sideload Test:**
   - Verify APK size `<= 85 MB` (`arm64-v8a` split).
   - Sideload onto Redmi Note 8 Pro, confirm cold start `< 2s`, full-screen camera + corner resize at 60fps, `Select text` offline latency `< 1s` on a cropped paragraph, and small bottom-left `Add photo` -> Crop -> Select text flow working cleanly with zero internet connection.
