# Mobile OCR & Font Generalization Roadmap — **MayekLens / MayekFormer-2D v2.2**

> [!NOTE]
> **Related Technical Blueprint:** For the full first-principles `MayekFormer-2D` architecture specification, 56-character Meetei Mayek Unicode tables (`U+ABC0–U+ABFF`), Mermaid architecture diagram, loss equations, and 3-stage handwriting/EMA pipeline (for NIELIT Imphal B.Tech thesis documentation), see [ARCHITECTURE_AND_PHASE0_BLUEPRINT.md](ARCHITECTURE_AND_PHASE0_BLUEPRINT.md).

## Goal Description

Build Manipur's strongest open, **offline-capable Meetei Mayek (`U+ABC0–U+ABFF`) OCR engine and Google Lens-style Android app** for a solo NIELIT Imphal B.Tech Final-Year Project:
- **Printed digital/textbook text:** `>=97%` Character Accuracy (**Achieved: `99.99%` clean / `99.74%` textbook photo**)
- **Newspapers (*Poknapham*, *Sangai Express*, *Hueiyen Lanpao*) & Manipuri Music Video subtitles:** `>=88–95%` Character Accuracy (**Achieved on multi-font val: `98.77%` newsprint / `99.23%` MV subtitle; field-tested `98% conf` on real Hueiyen Lanpao newsprint**)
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
| **Phase 2: Mobile ONNX INT8 & Offline Lens Android App** | **COMPLETE (`f8ab1ce`)** | Opset-17 + Dynamic `QUInt8` ONNX export (`scripts/export_onnx_mobile.py`) with **zero accuracy loss** (`99.65%` App INT8 vs `99.64%` PyTorch FP32, `99.6%` exact line match). Full native Kotlin + Jetpack Compose + CameraX app (`android_app/`) compiled on Colab into `MayekLens-OCR-v2.1-arm64-v8a.apk` (`56.89 MB`). |
| **Phase 2.1: On-Device Pipeline Fixes & Parity (`v2.1.1`)** | **COMPLETE (`5451e24`)** | Fixed all 6 field-test bugs verified via `scripts/verify_mobile_pipeline.py` (`43/43 pytest` passing): (1) median-edge right-padding + safe grayscale dark-mode auto-inversion + dynamic mult-of-32 widths (~20% faster, `99.63%` acc), (2) BGR DBNet + 2×2 dilation + pre-recognition horizontal line merging + 45%-overlap sub-glyph island absorption, (3) sub-pixel `ContentScale.Fit` box overlay alignment (`BitmapUtils.computeFittedCropGeometry`), (4) fast-path top-2 orientation early-exit & prediction caching, (5) `MeeteiVocab.kt` 1:1 `unicode_grammar.py` parity + 1-tap `"View result"` pill. Built `MayekLens-OCR-v2.1.1-arm64-v8a.apk` (`56.89 MB`) -> field-tested **`98% conf`** on real Hueiyen Lanpao newsprint! |
| **Phase 2.2: Multi-Column Newspaper Layout, Punctuation/Cheitap & Noto `Apun+Unap` (`v2.2`)** | **NEXT (Priority #1)** | Root-caused from `v2.1.1` Redmi Note 8 Pro field tests: (1) **Vertical-gutter XY-cut multi-column newspaper detector** separating banner headlines from 2–4 body columns so columns read top-to-bottom without horizontal merging/squeezing, (2) fix `corpus_builder.py` stripping `꯫` & missing newspaper punctuation (`,`, `.`, `:`, `(`, `)`, `-`, decimal Meetei numbers) + allow Latin punctuation runs in `RATHA99`, (3) add dedicated **Noto Sans `Apun Iyek (꯭)` + `Unap (ꯨ)`** minimal-pair drills (`C1+꯭+C2` vs `C1+꯭+C2+ꯨ`) & guard against heavy erosion/downsampling blur, (4) warm-start fine-tune `v2.2` + tune `Ultra Refine` (`conf<0.72`, `maxPasses=1`) & zero-overlap `midY` vertical clamping -> ship `MayekLens-OCR-v2.2-arm64-v8a.apk`. |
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

### 3. Phase 2.1 (`v2.1.0` vs. `v2.1.1`) End-to-End Mobile Pipeline A/B Parity (`scripts/verify_mobile_pipeline.py`)

| Scenario (6-Line Multi-Paragraph) | `v2.1.0` (Legacy) | `v2.1.1` (Fixed) |
| :--- | :--- | :--- |
| Dark Mode `#000000` (Pure Black) | 11 boxes, `83.10%` acc, `45.61%` DiacER | **6 boxes, `100.00%` acc, `0.00%` DiacER** (`inv=6/6`) |
| Dark Mode `#121212` (Material UI) | 7 boxes, `87.79%` acc, `31.58%` DiacER | **6 boxes, `100.00%` acc, `0.00%` DiacER** (`inv=6/6`) |
| Light Mode `#FFFFFF` (Clean Print) | 6 boxes, `93.43%` acc, `14.04%` DiacER | **6 boxes, `100.00%` acc, `0.00%` DiacER** (`inv=0/6`) |
| MV Yellow Subtitle on Dark Scene | 7 boxes, `94.84%` acc, `15.79%` DiacER | **6 boxes, `100.00%` acc, `0.00%` DiacER** (`inv=0/6`) |
| Dynamic Mult-of-32 Width (300 Val Lines) | Fixed buckets: `99.63%`, `298.4 ms` mean | **Dyn32: `99.63%`, `237.6 ms` mean (~20% faster)** |

---

## Engineering Lessons Learned (Redmi Note 8 Pro Field Tests — `v2.1` & `v2.1.1`)

1. **ONNX Export Portability Gotchas (Solved in `v2.1`):**
   - `torch.eye(l, dtype=torch.bool)` emits `EyeLike(9)` with bool dtype, unsupported on ONNX Runtime CPU; precomputing an `eye_tbl` buffer eliminates it cleanly.
   - Precomputed 2D/1D RoPE tables + explicit `MatMul`/`Softmax` attention + `MatMul`-based `SoftBandVerticalRouter` export to opset 17 with `< 1.3e-5` FP32 drift across dynamic widths `[96..768]`.
2. **Preprocessing & Detection Parity (Solved in `v2.1.1`):**
   - Replacing hardcoded `Color.WHITE` padding with rightmost-4-column median-edge RGB padding (`dataset.py:89`) + safe grayscale dark-mode inversion eliminated trailing digit hallucinations completely (`83.10% -> 100.00%`).
   - Switching `ch_PP-OCRv3_det_infer.onnx` to **BGR**, adding 2×2 dilation, merging horizontal fragments BEFORE cropping, and absorbing 45%-overlapping tiny sub-glyph/diacritic islands turned fragmented word slices into unbroken lines (`rathayek` `9 -> 3` lines, `91.51% -> 99.06%`).
   - Mapping overlay boxes via a shared `BitmapUtils.computeFittedCropGeometry()` helper fixed letterbox drift to sub-pixel precision.
3. **Multi-Column Newspaper Layout & Rare Diacritic/Punctuation Findings (Scoped for `v2.2`):**
   - **Multi-column gutters:** `v2.1.1` achieved `98% conf` on single-column Hueiyen Lanpao newsprint (`Newspaper1.jpeg`), but on 3-column articles (`Newspaper2.jpeg`), horizontal merging (`maxGapRatio = 1.85f`) bridged narrow column gutters. Vertical-gutter XY-cut column segmentation before horizontal merging fixes both reading order and 3× glyph horizontal resolution.
   - **Cheikhei (`꯫`) & Newspaper Punctuation:** `corpus_builder.py:49` (`_SENT_SPLIT_RE`) stripped `꯫` from natural training sentences, and `RATHA99_FORBIDDEN_PASSTHROUGH` dropped lines with decimal `.` / ASCII digits. Preserving mid-line `꯫`, adding newspaper punctuation drills (`,`, `.`, `:`, `(`, `)`, `-`), and routing Latin punctuation through fallback fonts in `RATHA99` closes this gap cleanly.
   - **Noto Sans `Apun Iyek (꯭)` + `Unap (ꯨ)`:** In Noto Sans Meetei Mayek, *Unap* (`ꯨ`) sits directly against the *Apun* (`꯭`) underline bar, and Phase 1 had only ~25 (`~0.05%`) Noto examples of `C1+꯭+C2+ꯨ`. Targeted minimal-pair drills (`C1+꯭+C2` vs `C1+꯭+C2+ꯨ`), guarded morphological erosion, and sharper crop downsampling address this directly in `v2.2`.
   - **Ultra Refine Speed:** Tightening `Ultra Refine` from `conf < 0.85` / 2 passes to `conf < 0.72` / 1 pass with cache reuse cuts mobile Ultra latency by ~3× (while `Fast CTC` remains the high-speed default with identical `99.65%` accuracy).
