# Session Handoff — **MayekLens: Phase 2.1 Android App Bug-Fix & Tuning Sprint**

**Last Updated:** 2026-12-02 (Phase 1 `v2.1` Trained `99.58%` + Phase 2 `56.89 MB` APK Built & First Redmi Note 8 Pro Field Test Completed — Root Causes Diagnosed!)  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Target Device:** Redmi Note 8 Pro (`Helio G90T`, `arm64-v8a`, `6 GB RAM`, `~1 GB` free storage)

---

## 1. IMMEDIATE PRIORITY FOR NEXT SESSION: Fix 6 Root-Caused Bugs in `android_app/`

First sideload test of `MayekLens-OCR-v2.1-arm64-v8a.apk` (`56.89 MB`) on the Redmi Note 8 Pro **installed and ran completely offline** (live camera, photo picker, 4-corner cropper, DBNet detection, ONNX INT8 inference, and results sheet all executed without crashing), **BUT a dark-mode multi-line Meetei Mayek screenshot revealed severe OCR garbling, misaligned box overlays, and `12,620 ms` latency.**

We already proved on Colab (500 stratified val lines, exact Android ONNX files) that the **INT8 recognizer itself has ZERO accuracy loss** (`99.65%` ONNX INT8 vs `99.64%` PyTorch FP32, `99.6%` exact line match). Every observed failure comes from **Android-side detection, preprocessing, overlay geometry, and latency bugs**, all 100% root-caused below:

### Bug 1 (CRITICAL — Accuracy): `MayekFormerRecognizer.kt` Hardcoded `Color.WHITE` Right-Padding + Dark-Mode Polarity Mismatch
- **File:** [android_app/app/src/main/java/com/mayeklens/ocr/ml/MayekFormerRecognizer.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/MayekFormerRecognizer.kt) (`preprocessLine`, lines ~44–62)
- **What went wrong:**
  1. Training (`src/mayek_ocr/data/dataset.py:87-91`) pads right edges with the **median color of the rightmost 4 columns (`edge_col`)**. `MayekFormerRecognizer.kt` instead hardcoded `canvas.drawColor(Color.WHITE)`. On a white-on-black dark-mode screenshot, that paints a blinding white vertical cliff right at the end of every word crop — causing hallucinated trailing digits (`1`, `2`, `7`, `3`, `9`, `9`, `(`).
  2. Pure white-on-`#000000` dark-mode UI screenshots are out-of-distribution for `clean_print`/`textbook_photo`/`newsprint` (which are dark ink on light backgrounds).
- **Exact Fix:**
  1. **Median-edge right-padding:** Sample the median RGB of the rightmost 4 columns of `resized` (exact mirror of `dataset.py:89`) and fill the bucket canvas with that color instead of `Color.WHITE`.
  2. **Auto Dark-Mode Polarity Normalization (optional/smart):** Compute median border luminance (top/bottom/left/right 2px border) vs 90th-percentile interior luminance. If border luminance `< 75` AND interior 90th-percentile `> border + 70` AND low chroma (grayscale/dark-mode screenshot, not a colorful MV subtitle), invert the crop (`255 - r, 255 - g, 255 - b`) so dark-mode screenshots become crisp black-on-white (`99.99%` accuracy domain!). *Verify on both dark-mode screenshots AND `clippings/music1..6.png` so colorful MV subtitles are never harmed!*

### Bug 2 (CRITICAL — Accuracy & 3× Speedup): `DbNetDetector.kt` Slices Bottom Strokes, Uses RGB Instead of BGR, and Does Not Merge Horizontal Word Fragments Before Cropping
- **File:** [android_app/app/src/main/java/com/mayeklens/ocr/ml/DbNetDetector.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/DbNetDetector.kt) (lines ~55–185)
- **What went wrong (directly visible on Redmi Note 8 Pro screenshot):**
  1. **Channel order bug:** Bundled `ch_PP-OCRv3_det_infer.onnx` (PaddleOCR/RapidOCR) expects **BGR** channel order normalized with ImageNet `mean/std` (`0.485, 0.456, 0.406`), whereas `DbNetDetector.kt` fed **RGB**.
  2. **Horizontal fragmentation:** A 6-line paragraph produced **17 separate overlapping word boxes** (3–4 fragments per line) with box edges slicing mid-character! `OcrEngine.kt` ran `MayekFormerRecognizer` 17 separate times on tiny sliced word fragments and only merged text *after* recognition.
  3. **Tight vertical unclip / bottom clipping:** DBNet predicts a shrunk core (~40% inset). Using `expand * 0.70f` + `padBot = 0.14f` clipped bottom strokes and *Apun* (`꯭`) bars on several fragments.
- **Exact Fix:**
  1. Switch `DbNetDetector.kt` input tensor to **BGR** order (`b, g, r`) matching `RapidOCR` / OpenCV.
  2. Increase vertical unclip expansion cleanly (`expandY = expand * 1.05f`, keep `padTop = max(7, (lineH * 0.26f).toInt())`, increase `padBot = max(6, (lineH * 0.22f).toInt())`, `padSide = max(6, (lineH * 0.20f).toInt())`).
  3. **Pre-Recognition Horizontal Line Merging (`mergeBoxesIntoLines`):** Before cropping for `MayekFormer`, merge horizontally adjacent/overlapping boxes on the same visual row (vertical center delta `<= 0.50 * min(h1, h2)` AND horizontal gap `<= 1.8 * min(h1, h2)`, capped at max aspect ratio `w/h <= 14.0` so lines fit cleanly inside the `W=768` bucket without squeezing!). This turns 17 sliced fragments -> **6 clean full lines**, eliminating mid-word cuts AND delivering an immediate **~3× speedup**.
  4. **Verify exact parity in Python first!** Write a quick Python mirror of `DbNetDetector.kt` (including BGR + BFS + unclip + `mergeBoxesIntoLines`) and run it on Colab against the user's dark-mode test screenshot AND `clippings/` (`Newspaper1.jpeg`, `Newspaper2.jpeg`, `music1..6.png`) to visually inspect the boxes and OCR text BEFORE rebuilding the APK!

### Bug 3 (HIGH — UI Visual Alignment): `PhotoCropScreen.kt` Teal Detection Boxes Float Above the Text
- **File:** [android_app/app/src/main/java/com/mayeklens/ocr/ui/PhotoCropScreen.kt](android_app/app/src/main/java/com/mayeklens/ocr/ui/PhotoCropScreen.kt) (lines ~122–146)
- **What went wrong:** The photo renders with `ContentScale.Fit` (letterboxed inside `stageSize` with top/bottom offsets `offX, offY, drawW, drawH`). While `BitmapUtils.cropFittedPhoto` properly computed the intersection with `(offX, offY, drawW, drawH)`, the `Canvas` overlay mapped `lastResult.lines` onto raw `selection.left * size.width .. selection.bottom * size.height`, causing every teal box to float upward into the black letterbox margin above the text!
- **Exact Fix:** Compute the exact fitted crop screen rectangle (`cropScreenRect = intersect(selectionScreenRect, fittedImageRect)`) via a shared helper in `BitmapUtils.kt`, and map `lastResult.lines` strictly into `cropScreenRect`! Also clear `lastResult` whenever the user drags the selection handles so stale boxes never drift.

### Bug 4 (HIGH — Latency `12,620 ms` -> Target `< 2,000 ms`): Eliminate Wasted Orientation Passes & Redundant Ultra Refine Passes
- **Files:** [OrientationDetector.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/OrientationDetector.kt), [OcrEngine.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/OcrEngine.kt)
- **What went wrong:**
  1. `OrientationDetector.kt` ran **2 full DBNet calls + up to 12 extra `MayekFormer` probe calls** (`0°`, `180°`, `90°`, `270°`) because chopped white-on-black fragments failed the `score >= 1.15` early-exit threshold — and then `OcrEngine.kt` re-ran `MayekFormer` on ALL 17 fragments from scratch!
  2. When `Ultra Refine` was toggled ON, low-confidence chopped crops triggered 2 extra Transformer decoder passes per fragment (`+4–6s`).
- **Exact Fix:**
  1. **Reuse `0°` probe predictions** or check box aspect ratio FIRST: when `medianAspect(boxes0) >= 1.25f`, skip `90°/270°` completely (only compare `0°` vs `180°` on **top-2** largest merged lines, and skip `180°` completely if `0°` mean confidence `>= 0.86` and Meetei letter ratio `>= 0.60`!). That drops upright scans from **14+ model calls** down to **1 DBNet + N merged lines**!
  2. **Skip orientation probing entirely when `boxes` has 0 lines or user selected fixed `0°`**; consider setting a crisp indicator badge showing when Auto-Orientation ran vs fast-path.
  3. **Cache/tune ONNX Runtime execution:** Keep `Fast CTC` as default (we proved `99.65%` vs `99.65%` Ultra — literally identical accuracy!), and in `MayekFormerRecognizer.kt` pass `ORT_ENABLE_ALL` + benchmark `intraOpNumThreads = 4` vs `2` on ARM64 big.LITTLE (Helio G90T has 2× A76 big cores + 6× A55 little cores; sometimes `2` threads pinned to big cores is faster than `4` threads stalling on A55 cores!).
  4. **Tighter bucket selection:** Add `width_buckets = [128, 192, 256, 384, 512, 768]` or verify dynamic `W = ceil(scaledW / 16) * 16`! Wait: `MayekFormerONNXFastCTC` ALREADY supports **any dynamic `W` divisible by 4** (not just the 5 training buckets — verify exact accuracy on arbitrary multiples of 16/32 on Colab!). Using `W = ceil(scaledW / 32) * 32` avoids wasting 40% compute padding a `140px` crop all the way to `256px`!

### Bug 5 (MEDIUM — UX Polish & Diagnostics on Device):
- **Camera Live Viewfinder (`CameraLensScreen.kt`):**
  1. Verify `PreviewView.bitmap` crop resolution on Redmi Note 8 Pro — consider adding an optional high-res `ImageCapture` fallback if `PreviewView.bitmap` is blurry on small newspaper print, OR confirm `PreviewView` resolution is crisp (`>= 1080p`).
  2. When `OcrResultSheet` is dismissed, keep a subtle floating `"View last result"` chip if user wants to reopen it without re-scanning.
  3. Add an optional **"Debug: Save/Show Preprocessed Crops"** or bounding-box toggle check so field bugs can be diagnosed instantly.
- **Check `MeeteiVocab.kt` vs `unicode_grammar.py`:**
  - Double-check `MeeteiVocab.repairOrthotactics` in Kotlin against `unicode_grammar.py`!
  - **WAIT — POTENTIAL BUG FOUND WHILE AUDITING `MeeteiVocab.kt`:**
    Look at `MeeteiVocab.kt` line 133:
    `fun isVocalicCheitap(ch: Char): Boolean = ch in '\uABE3'..'\uABE9'`
    And `U+ABEA` is `NUNG_CHAR` (`ꯪ`). Check `src/mayek_ocr/unicode_grammar.py` to make sure `U+ABE3..U+ABE9` + `U+ABEA` + `U+ABEC` + `U+ABED` + Lonsum (`U+ABDB..U+ABE2`) rules match 100% (e.g., whether *Nung* `ꯪ` or *Lum* `꯬` can follow a vocalic Cheitap or Lonsum, and whether `repairOrthotactics` accidentally strips valid `ꯪ` or `꯬`!). Audit `MeeteiVocab.kt` line-by-line against `src/mayek_ocr/unicode_grammar.py`!

### Bug 6 (HIGH — Real-World Verification Gate BEFORE Shipping Next APK!):
- **NEVER ship a rebuilt APK without first testing the exact Android detection + preprocessing + INT8 ONNX pipeline in Python on Colab against:**
  1. The user's dark-mode screenshot (like the one from this session — ask user if they want to drop 2–3 failing phone screenshots into `clippings/` or Drive!),
  2. All 8 real clippings in `clippings/` (`Newspaper1.jpeg`, `Newspaper2.jpeg`, `music1..6.png`),
  3. Standard light-mode Noto Sans text (`ꯏꯪꯂꯤꯁ`, multi-paragraph pages).
- Verify: clean merged line boxes (zero sliced letters, zero upward offset), `>= 90–99%` visual readability, and `<= 2–3s` latency on Redmi Note 8 Pro!

---

## 2. What Has Been Built, Verified & Persisted (Current Baseline @ `f8ab1ce`)

### Phase 0 & Phase 1 — Model Training (`MayekFormer-2D v2.1`) — **COMPLETE**
- **4-Family Balanced Synthetic Engine (`src/mayek_ocr/data/synth_printed.py` & `fonts/`):**
  - Exact verified Manipuri fonts bundled in `fonts/`: `NotoSansMeeteiMayek` (8 weights), `Eeyek-Regular.ttf` (SIL v2.000), `RATHA99.TTF` + `RATHA.TTF` (Hueiyen Lanpao newspaper), `rathayek.TTF` (MV credits & signboards), audited 56-char `RATHA99` keymap (`U+ABE2 ꯢ -> '='`, forbidden ASCII `0-9/!/.` passthrough).
  - Generated **47,999 train / 3,000 val** lines (`newsprint` 30%, `mv_subtitle` 25%, `textbook_photo` 20%, `signboard_wild` 15%, `clean_print` 10%) -> archived to Drive `synth_phase1.tar` (`392.3 MB`) + `qa_contact_sheet_phase1.png`.
- **Warm-Start Training (`phase1_v21`, 14 epochs on Colab T4 FP16 from `week1_poc/best.pt`):**
  - Final Epoch 14/14: **`99.58%` Ultra / `99.56%` Fast-CTC** (`DiacER = 0.50%`), saved at `/content/drive/MyDrive/MayekLens/checkpoints/phase1_v21/best.pt` (`262.45 MB`).
  - **Phase 0 vs Phase 1 Per-Profile Benchmark (3,000 val lines):**
    - Overall: `70.10%` -> **`99.35%`** (`+29.25%`)
    - `clean_print`: `90.19%` -> **`99.99%`** (`0.00%` DiacER)
    - `textbook_photo`: `79.99%` -> **`99.74%`** (`+19.75%`)
    - `signboard_wild`: `80.00%` -> **`99.77%`** (`+19.77%`)
    - `newsprint`: `61.30%` -> **`98.77%`** (`+37.47%`)
    - `mv_subtitle`: `58.76%` -> **`99.23%`** (`+40.47%`)

### Phase 2 — Mobile ONNX INT8 Export & Offline Android App — **BUILT, NEEDS PHASE 2.1 FIXES**
- **ONNX opset-17 + Dynamic INT8 (`scripts/export_onnx_mobile.py` + `tests/test_onnx_export.py`, `39/39 pytest` passing):**
  - Precomputed RoPE & diagonal mask buffers (zero `Range`/`Einsum`/`EyeLike(bool)` ops), `MatMul`/`Gemm` quantized to `QUInt8` while keeping 2D Conv IBN stem in `FP32`.
  - **Actual PyTorch vs App INT8 Parity (500 stratified val lines, 100/profile):**
    - PyTorch Fast-CTC `99.64%` vs **App INT8 Fast-CTC `99.65%`** (`+0.02%` delta, `0.40%` vs `0.40%` DiacER, **`99.6%` exact line match**).
    - PyTorch Ultra `99.63%` vs **App INT8 Ultra `99.65%`** (`0.43%` vs `0.43%` DiacER, **`99.6%` exact line match**).
- **Android App (`android_app/`, Kotlin + Jetpack Compose + Material 3 + CameraX + `onnxruntime-android`):**
  - Built cleanly on Colab ephemeral `/content/work/android-sdk` (API 34) + Gradle 8.9 -> **`56.89 MB`** signed release APK (`arm64-v8a` only, zero `INTERNET` permission).
  - Bundled ML assets: `mayekformer_ctc_int8.onnx` (`30.31 MB`), `mayekformer_refine_int8.onnx` (`4.87 MB`), `dbnet_ppocrv4_int8.onnx` (`ch_PP-OCRv3_det_infer.onnx`, `2.32 MB`), `vocab_mtei.json`, `NotoSansMeeteiMayek` Regular/Bold fonts.

### Persisted Google Drive Artifacts (`/content/drive/MyDrive/MayekLens/` on `authuser=3`)
- `checkpoints/phase1_v21/best.pt` (`262.45 MB` — Epoch 14, `99.58%` val acc) + `last.pt`, `history.json`
- `checkpoints/week1_poc/best.pt` (`262.45 MB` — Phase 0 Noto baseline)
- `synth_phase1.tar` (`392.3 MB` — 48K train / 3K val multi-font + newsprint + MV dataset) + `qa_contact_sheet_phase1.png`
- `releases/mobile_onnx/` (`mayekformer_ctc_int8.onnx`, `mayekformer_refine_int8.onnx`, `dbnet_ppocrv4_int8.onnx`, `vocab_mtei.json`, `onnx_parity_report.json`)
- `releases/MayekLens-OCR-v2.1-arm64-v8a.apk` (`56.89 MB` — first field-test build; overwrite/version as `v2.1.1` once Phase 2.1 fixes are verified!)

---

## 3. Locked System Constraints & Gotchas

1. **Local Windows `C:` Drive (`~16 GB` free):** Keep `c:\Users\Renn\Documents\Projects\AI\` strictly lightweight (`<5 MB`). NEVER install Android Studio/SDK, PyTorch, or store checkpoints/APKs locally. Run all Python tests, ONNX benchmarks, and Gradle APK builds on Colab (`/content/work/android-sdk`).
2. **Colab Pro & `colab-mcp`:**
   - Account: `authuser=3`. Persistent Drive: `/content/drive/MyDrive/MayekLens/`.
   - `colab-mcp` `run_code_cell` has a **3-minute MCP timeout**! For Gradle `assembleRelease` (takes ~3–6 min cold, ~1–2 min warm), run it via `subprocess.Popen` logging to `/content/work/gradle.log` and poll with a quick status cell or `schedule` timer instead of blocking `run_code_cell`.
   - `colab-mcp` has a `1 MB` WebSocket frame limit — never call `get_cells(includeOutputs=True)` on cells with large inline PNG outputs.
3. **Local Untracked Files (DO NOT commit blindly):** `clippings/` (`Newspaper1/2.jpeg`, `music1..6.png`), `notebooks/updated_week1_hod_poc.ipynb`.
4. **Target Phone Constraints (Redmi Note 8 Pro):** Strictly **OCR-only** (no translation / IndicTrans2 weights), `arm64-v8a` only, keep APK `<= 65–80 MB`.

---

## 4. Step-by-Step Execution Plan for the Incoming Session

1. **Audit & Reproduce in Python First (10 min):**
   - Audit `MeeteiVocab.kt` (`repairOrthotactics` & CTC decode) line-by-line against `src/mayek_ocr/unicode_grammar.py`.
   - Write a Python mirror of `DbNetDetector.kt` + `MayekFormerRecognizer.kt` (`scripts/verify_mobile_pipeline.py`) and run it on Colab against a dark-mode white-on-black test image + `clippings/` to verify BGR DBNet + unclip + pre-recognition horizontal line merging + median-edge padding + dark-mode auto-inversion achieve `>=95–99%` accuracy before touching Gradle.
2. **Apply All 5 Kotlin Fixes (`android_app/`):**
   - `DbNetDetector.kt`: BGR input order, generous vertical unclip (`padTop=0.26*h`, `padBot=0.22*h`), and `mergeBoxesIntoLines()` BEFORE cropping.
   - `MayekFormerRecognizer.kt`: median-edge right-padding (matching `dataset.py:89`), safe dark-mode auto-polarity inversion, and dynamic width rounding (e.g., multiples of 32 up to 768 if verified lossless).
   - `PhotoCropScreen.kt` + `BitmapUtils.kt`: fix teal box overlay alignment inside `ContentScale.Fit` letterbox rect and clear stale boxes on crop drag.
   - `OrientationDetector.kt` + `OcrEngine.kt`: fast-path orientation early-exit (skip `90°/270°` when `medianAspect >= 1.25f`, skip `180°` when `0°` confidence `>= 0.86` & Meetei purity `>= 0.60`, reuse `0°` probe predictions) to cut Redmi Note 8 Pro latency from **`12.6s` -> `< 2.5s`**.
   - `MeeteiVocab.kt`: fix any orthotactic edge case found in audit.
3. **Rebuild & Verify `MayekLens-OCR-v2.1.1-arm64-v8a.apk` on Colab:**
   - Run `pytest tests/ -v`, run `scripts/verify_mobile_pipeline.py`, rebuild release APK via background Gradle on Colab, save to `/content/drive/MyDrive/MayekLens/releases/MayekLens-OCR-v2.1.1-arm64-v8a.apk`, and hand over to the user for Redmi Note 8 Pro re-test!
