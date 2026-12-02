# Mobile OCR & Font Generalization Roadmap — **MayekLens / MayekFormer-2D v2.1+**

> [!NOTE]
> **Related Technical Blueprint:** For the full first-principles `MayekFormer-2D` architecture specification, 56-character Meetei Mayek Unicode tables (`U+ABC0–U+ABFF`), Mermaid architecture diagram, loss equations, and 3-stage handwriting/EMA pipeline (for NIELIT Imphal B.Tech thesis documentation), see [ARCHITECTURE_AND_PHASE0_BLUEPRINT.md](ARCHITECTURE_AND_PHASE0_BLUEPRINT.md).

## Goal Description

Build Manipur's strongest open, **offline-capable Meetei Mayek (`U+ABC0–U+ABFF`) OCR engine and Google Lens-style Android app** for a solo NIELIT Imphal B.Tech Final-Year Project:
- **Printed digital/textbook text:** `>=97%` Character Accuracy (**Achieved: `99.99%` clean / `99.74%` textbook photo**)
- **Newspapers (*Poknapham*, *Sangai Express*, *Hueiyen Lanpao*) & Manipuri Music Video subtitles:** `>=88–95%` Character Accuracy (**Achieved on multi-font val: `98.77%` newsprint / `99.23%` MV subtitle**)
- **Unseen legible handwriting (Phase 3):** `>=90%` Character Accuracy
- **Standalone Offline Android App (Redmi Note 8 Pro — Helio G90T, 6 GB RAM, ~1 GB free storage):** Pure **OCR-only** Google Lens-style full-screen camera app (`<= 80 MB` APK, zero bundled MT weights — **Built: `56.89 MB` `arm64-v8a` APK**).

---

## Locked Project Constraints (CRITICAL)

1. **Local Windows `C:` Drive Space (`~16 GB` free):**
   - Keep `c:\Users\Renn\Documents\Projects\AI\` strictly lightweight (`<5 MB` code/configs/tests/tiny assets).
   - **NEVER** download datasets, install heavy CUDA PyTorch, install full multi-GB Android Studio/SDK images, or store model checkpoints on `C:`.
   - Run **all training, ONNX export/quantization, and Android Gradle APK builds** on **Google Colab Pro** (`/content/work/` ephemeral NVMe + `/content/drive/MyDrive/MayekLens/` persistent storage on `authuser=3`).
2. **Target Phone Hardware Constraint (Redmi Note 8 Pro 6/64, ~1 GB Free Storage):**
   - **Strictly OCR-only on-device** — do **NOT** bundle `IndicTrans2` or `NLLB-200` in the Android APK.
   - Use **ONNX Runtime (`onnxruntime-android`, `arm64-v8a` only)** with **`INT8` quantized `MayekFormer-2D` (`30.3 MB` Fast-CTC + `4.9 MB` Ultra-Refine)** + **PP-OCR Mobile DBNet (`2.3 MB`)** -> **`56.89 MB`** total release APK, zero `INTERNET` permission.

---

## Execution Roadmap & Verified Results

| Phase | Status | Key Deliverables & Verified Numbers |
| :--- | :--- | :--- |
| **Phase 0: Core Engine & Web PoC** | **COMPLETE (`01d39f8`)** | Canonical 56-char Unicode grammar + 3-slot factorization, 56-char ArUco A4 handwriting sheet + extractor, `MayekFormer-2D v2` (`21.85M` params), 26K synthetic dataset, Epoch-12 T4 checkpoint (`99.99%` val acc on Noto), live Colab Gradio PoC with auto-orientation (`0°/90°/180°/270°`), Meiteilon sentence grouping, noise filter, touch cropper. |
| **Phase 1: Newspaper & Music-Video Font Generalization (`v2.1`)** | **COMPLETE (`f8ab1ce`)** | Found exact Hueiyen Lanpao (`RATHA99.TTF`, `RATHA.TTF`) & MV/signboard (`rathayek.TTF`) fonts + SIL `Eeyek-Regular.ttf` + 8 weights of `NotoSansMeeteiMayek`. Audited 56-char `RATHA99` keymap. Generated **47,999 train / 3,000 val** multi-font lines (`newsprint`, `mv_subtitle`, `textbook_photo`, `signboard_wild`, `clean_print`, archived `synth_phase1.tar` `392.3 MB`). Warm-started 14 epochs on T4 -> **`99.58%` Ultra / `99.56%` Fast-CTC (`DiacER=0.50%`)**. |
| **Phase 2: Mobile ONNX INT8 & Offline Lens Android App** | **BUILT (`56.89 MB`)** | Opset-17 + Dynamic `QUInt8` ONNX export (`scripts/export_onnx_mobile.py`, `39/39 pytest` passing) with **zero accuracy loss** (`99.65%` App INT8 vs `99.64%` PyTorch FP32, `99.6%` exact line match). Full native Kotlin + Jetpack Compose + CameraX app (`android_app/`) compiled on Colab into `MayekLens-OCR-v2.1-arm64-v8a.apk` (`56.89 MB`). |
| **Phase 2.1: On-Device Pipeline Bug Fixes & Speed Tuning** | **NEXT (Priority #1)** | Fix 5 root-caused field-test issues discovered on Redmi Note 8 Pro: (1) median-edge right-padding + dark-mode polarity normalization in `MayekFormerRecognizer.kt`, (2) BGR channel order + wider vertical unclip + pre-recognition horizontal line merging in `DbNetDetector.kt`, (3) `ContentScale.Fit` box overlay alignment in `PhotoCropScreen.kt`, (4) fast-path orientation early-exit & latency reduction (`12.6s -> <2.5s`), (5) `MeeteiVocab.kt` orthotactic audit + end-to-end Python-mirror verification on real screenshots before shipping `v2.1.1`. |
| **Phase 3: Handwriting Expansion & Thesis/Paper Polish** | **LATER** | Collect 30+ filled A4 handwriting sheets via `sheet_to_font.py` + real notebook crops, run Stage 2 fine-tuning + Stage 3 Dual-Head EMA semi-supervised self-training, CRNN/SVTR baseline ablation tables, NIELIT Imphal thesis documentation. |

---

## Verified Experimental Benchmarks (Thesis-Ready)

### 1. Phase 0 (`week1_poc`) vs. Phase 1 (`v2.1`) — 3,000 Multi-Font Validation Lines
Evaluated on Colab T4 across all 4 balanced font families (`NotoSansMeeteiMayek`, `Eeyek`, `RATHA_Newspaper`, `Rathayek_MV`):

| Visual Profile | Phase 0 Char Acc | Phase 1 (`v2.1`) Char Acc | Gain | Phase 1 DiacER |
| :--- | :---: | :---: | :---: | :---: |
| **Overall (3,000 lines)** | `70.10%` | **`99.35%`** | **`+29.25%`** | `0.59%` |
| `clean_print` | `90.19%` | **`99.99%`** | `+9.80%` | **`0.00%`** |
| `textbook_photo` | `79.99%` | **`99.74%`** | `+19.75%` | `0.27%` |
| `signboard_wild` | `80.00%` | **`99.77%`** | `+19.77%` | `0.09%` |
| `newsprint` | `61.30%` | **`98.77%`** | **`+37.47%`** | `1.07%` |
| `mv_subtitle` | `58.76%` | **`99.23%`** | **`+40.47%`** | `0.80%` |

### 2. Full PyTorch (`262 MB`) vs. Mobile App ONNX INT8 (`30.3 MB` + `4.9 MB`) — 500 Stratified Val Lines
Quantizing only `MatMul`/`Gemm` (Transformer + SwiGLU + TriBand projections) to `QUInt8` while preserving the 2D Conv IBN stem in `FP32` achieves **zero accuracy degradation**:

| Profile (100/each) | PyTorch Fast-CTC | App INT8 Fast-CTC | Delta | PyTorch Ultra | App INT8 Ultra | Exact Line Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean_print` | `100.00%` | `100.00%` | `+0.00%` | `100.00%` | `100.00%` | `100.0%` |
| `textbook_photo` | `99.74%` | `99.74%` | `+0.00%` | `99.74%` | `99.74%` | `100.0%` |
| `signboard_wild` | `99.81%` | `99.81%` | `+0.00%` | `99.73%` | `99.73%` | `100.0%` |
| `newsprint` | `99.04%` | `99.12%` | `+0.08%` | `99.12%` | `99.20%` | `98.0%` |
| `mv_subtitle` | `99.55%` | `99.55%` | `+0.00%` | `99.51%` | `99.51%` | `100.0%` |
| **Overall (500)** | **`99.64%`** | **`99.65%`** | **`+0.02%`** | **`99.63%`** | **`99.65%`** | **`99.6%`** |

- **Diacritic Error Rate (DiacER):** Identical (`0.40%` vs `0.40%` Fast CTC; `0.43%` vs `0.43%` Ultra Refine).

---

## Engineering Lessons Learned (First Redmi Note 8 Pro Field Test — `v2.1` APK)

1. **ONNX Export Portability Gotchas (Solved):**
   - `torch.eye(l, dtype=torch.bool)` emits `EyeLike(9)` with bool dtype, which ONNX Runtime CPU does not implement. Precomputing an `eye_tbl` buffer and slicing `[:l, :l]` eliminates `EyeLike` cleanly.
   - Precomputed 2D/1D RoPE tables + explicit `MatMul`/`Softmax` attention + `MatMul`-based `SoftBandVerticalRouter` (replacing `torch.einsum`) export cleanly to opset 17 with `< 1.3e-5` FP32 drift across dynamic widths `[128..768]`.
2. **Preprocessing Parity Is Critical (`MayekFormerRecognizer.kt` vs `dataset.py`):**
   - Training pads right edges with the **median color of the rightmost 4 columns** (`dataset.py:89`). Hardcoding `Color.WHITE` in Android created a harsh white edge artifact on dark-mode screenshots, triggering trailing digit hallucinations (`1, 2, 3, 7, 9`).
   - Dark-mode (white-on-black) screenshots should be auto-inverted to black-on-white when low-chroma dark background is detected.
3. **Line Detection Must Merge Horizontal Fragments *Before* Recognition (`DbNetDetector.kt`):**
   - `ch_PP-OCRv3_det_infer.onnx` expects **BGR** channel order (OpenCV convention), not RGB.
   - Recognizing 17 raw DBNet word fragments separately slices characters at box boundaries AND triples latency; merging same-row fragments into full visual lines *before* cropping gives the 2D-RoPE encoder full context and cuts calls 3×.
   - DBNet shrunk kernels require generous bottom expansion (`padBot >= 0.22 * lineH`) alongside `padTop >= 0.26 * lineH` so neither *Nung* (`ꯪ`) nor *Apun* (`꯭`) is clipped.
4. **Overlay Coordinate Mapping (`PhotoCropScreen.kt`):**
   - When displaying a photo with `ContentScale.Fit`, detection overlay boxes must be mapped into the intersection of `selection` and the fitted image viewport `(offX, offY, drawW, drawH)`, not raw `selection` bounds.
5. **Mobile Latency Engineering (`12.6s -> <2.5s` target on Helio G90T):**
   - Skipping `90°/270°` probes when horizontal box aspect `>= 1.25`, early-exiting `0°` without `180°` mirroring when `conf >= 0.86` & Meetei purity `>= 0.60`, merging DBNet boxes before recognition, and defaulting to `Fast CTC` (equal accuracy to `Ultra Refine`) eliminates ~75–80% of wasted mobile inference time.
