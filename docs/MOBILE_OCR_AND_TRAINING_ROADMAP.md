# Mobile OCR & Font Generalization Roadmap — **MayekLens / MayekFormer-2D v2.2**

> [!NOTE]
> **Related Technical Blueprint:** For the full first-principles `MayekFormer-2D` architecture specification, 56-character Meetei Mayek Unicode tables (`U+ABC0–U+ABFF`), Mermaid architecture diagram, loss equations, and 3-stage handwriting/EMA pipeline (for NIELIT Imphal B.Tech thesis documentation), see [ARCHITECTURE_AND_PHASE0_BLUEPRINT.md](ARCHITECTURE_AND_PHASE0_BLUEPRINT.md).

## Goal Description

Build Manipur's strongest open, **offline-capable Meetei Mayek (`U+ABC0–U+ABFF`) OCR engine and Google Lens-style Android app** for a solo NIELIT Imphal B.Tech Final-Year Project:
- **Printed digital/textbook text:** `>=97%` Character Accuracy (**Achieved: `99.99%` clean / `99.74%` textbook photo; `100.00%` exact on real dark-mode `NotoSans1.jpeg`**)
- **Newspapers (*Poknapham*, *Sangai Express*, *Hueiyen Lanpao*) & Manipuri Music Video subtitles:** `>=88–95%` Character Accuracy (**Achieved on `v2.2` multi-font val: `99.73%` Ultra / `99.71%` Fast-CTC, `DiacER = 0.35%`; real Hueiyen Lanpao 1-col `99.52% conf` & 3-col `99.30% conf` across 59 lines**)
- **Unseen legible handwriting (Phase 3):** `>=90%` Character Accuracy
- **Standalone Offline Android App (Redmi Note 8 Pro — Helio G90T, 6 GB RAM, ~1 GB free storage):** Pure **OCR-only** Google Lens-style full-screen camera app (`<= 80 MB` APK, zero bundled MT weights — **Built: `56.90 MiB` `arm64-v8a` APK `v2.2.0`**).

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
| **Phase 2.2: Multi-Column Newspaper Layout, Punctuation/Cheitap & Noto `Apun+Unap` (`v2.2.0`)** | **COMPLETE (`acf9cea`)** | Solved all 4 field findings from `v2.1.1`: (1) **Pure-Kotlin `O(W·H)` 2D integral-image ink projection + vertical-gutter detection + row-aware DBNet foreground carving before BFS** (zero OpenCV; cleanly separates `Newspaper2.jpeg` into **59 lines**: `2` top banners + `19` Col 0 + `19` Col 1 + `19` Col 2 with 3 anti-false-split guards), (2) preserved end-line & mid-line `꯫` (`35.3%` of lines) + Manipuri datelines/decimals/punctuation + `LegacyKeymap.split_legacy_runs()` for `RATHA99` Latin decimals + `2×2`-capped erosion + tight-crop newsprint & adjacent-line peek augmentations, (3) `Apun+Unap` minimal-pair drills (`20.2%` of lines, `55%` Noto-weighted) + progressive `2×` mipmap downsampling (`0.00%` DiacER on Noto minimal pairs), (4) 7-epoch T4 warm-start (`99.73%` Ultra / `99.71%` Fast-CTC, `DiacER=0.35%`, **`100.00%` INT8 ONNX exact parity**, `99.65%` zero-regression on `synth_phase1/val`) + `3×` faster Ultra Refine (`conf<0.72`, `maxPasses=1`, cache reuse `>=0.90`) -> built `MayekLens-OCR-v2.2-arm64-v8a.apk` (`56.90 MiB`, **`47/47 pytest`**). |
| **Phase 2.3: Ultra-Compact `MayekFormer-Nano-Rep` Compression & Speedup Sprint** | **COMPLETE (`aa93513+`)** | Engineered script-native **`MayekFormer-Nano-Rep`** (`src/mayek_ocr/models/mayekformer_nano.py`): MobileOne-style `RepMobileStem`, single 2D `RepOrthographicAxialBlock2D` (`3×3+3×1+1×5+1×1+id` -> `3×5` DWConv), `EarlyTriBandRouter` (`4×W' -> W'`), `O(W')` `Rep1DMixerBlock` (`k=3+7+15+id` -> `1×15` DWConv) + 1 global 1D-RoPE attention layer, and Orthotactic-FSM Speculative Early-Exit (`58.0%` exit rate with `0.00%` drop). Distilled 18 epochs from `v2.2.1` teacher (`39,970` train / `2,500` val, **`54/54 pytest`**). Algebraic Rep-fusion (`max_err = 1.33e-5`) collapses `3.58M -> 1.967M` params and **`8.25 -> 0.286 GMACs` (`28.8×` fewer MACs)**. Selective Percentile Static QDQ INT8 achieves **`3.22 MiB` (`9.42×` smaller; `2.35 MiB` / `12.89×` full static)**, **`99.35%` FP32 / `99.26%` Tight-INT8** on 2,500 val, **`28.96×` faster on 2-core CPU** (`319.7 -> 11.04 ms/line`), **`180.3×` faster on GPU FP16 `B=16`** (`1.774 ms/line`), and **59-line `Newspaper2.jpeg` in `0.93s` FP32 / `1.48s` INT8 vs `20.39s` for `v2.2.1` (`13.8×–22.0×` faster)**. |
| **Phase 3: Handwriting Expansion, MT Post-Training & Thesis/Paper Publication** | **NEXT** | (1) Present engaging technical showcase paper & live Redmi Note 8 Pro demo to NIELIT Imphal HoD for institutional backing; (2) Collect 30–50+ filled 56-char ArUco A4 handwriting sheets via campus drive + real notebook/signboard crops; (3) Run Stage 2 real fine-tuning + Stage 3 Dual-Head EMA semi-supervised self-training + `CRNN`/`SVTR-Tiny` baseline ablations (and optional `nano_rep_256` + QAT to close the remaining `0.45%` gap to `>=99.7%` at `~3.2 MiB`); (4) Optional cloud/companion post-trained `IndicTrans2` (`9×` `Aksharamukha` BPCC bridge) & `Qwen3.5-4B` LoRA ablation; (5) Complete NIELIT Imphal B.Tech thesis & ICDAR/ACL/ICML workshop manuscript. |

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

### 4. Phase 2.2 (`v2.2.0`) Verification Summary (`docs/metrics_archive.json`)

| Evaluation Suite | Result |
| :--- | :--- |
| `synth_phase22/val` (`2,500` lines: `35.3%` `꯫`, `20.2%` `Apun+Unap`, tight newsprint + punct) | **CTC `99.71%`** (`DiacER = 0.35%`) \| **Ultra `99.73%`** (`DiacER = 0.33%`) |
| ONNX INT8 vs PyTorch FP32 (`250` val samples, all 5 buckets + Refine) | **`100.00%` exact string agreement** (`cer_delta = 0.0`, `99.84%` CharAcc) |
| Zero-regression on `synth_phase1/val` (`n = 300`) | **`99.65%` CharAcc** (`0.43%` DiacER) |
| Noto Sans `Apun+Unap` minimal pairs (Regular/Medium/Bold, Light & Dark) | **`0.00%` DiacER** (`100%` discrimination of `C1+꯭+C2+ꯨ` vs `C1+꯭+C2`) |
| 4 Synthetic UI & MV Scenarios (`#000000`, `#121212`, `#FFFFFF`, MV Yellow) | **`100.00%` CharAcc / `0.00%` DiacER** (`6/6` boxes on all 4) |
| Real `NotoSans1.jpeg` (dark-mode Android screenshot) | **`99.93%` conf** (`6/6` lines exact, incl. `ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ ꯇꯝꯐꯝꯁꯪꯁꯤꯡꯗ`) |
| Real `Newspaper1.jpeg` (1-col Hueiyen Lanpao clipping) | **`99.52%` conf** (`19/19` lines, mid-line `꯫`, decimals, `ꯨ` restored) |
| Real `Newspaper2.jpeg` (3-col Hueiyen Lanpao + 2-line banner) | **`99.30%` conf** (`59/59` lines: `2` banner + `19` Col 0 + `19` Col 1 + `19` Col 2) |

### 5. Phase 2.3 Empirical Compression & Speedup Study (`MayekFormer-2D v2.2.1` vs. `MayekFormer-Nano-Rep-192`)
Distilled for 18 epochs (`39,970` train / `2,500` val, 4 fonts, 5 domains) from frozen `v2.2.1` teacher (`best.pt`), algebraically Rep-fused (`max_abs_err = 1.335e-5`), and quantized to Selective Percentile Static QDQ INT8 (9 sensitive boundary Conv/MatMul nodes kept in FP32):

| Model Variant | Params (Fused) | Size (MiB) | MACs (`W=384`) | 2,500-Val CharAcc | 2,500-Val DiacER | 250-Val Latency (`ms/line`) | Speedup vs `v2.2.1` CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MayekFormer-2D v2.2.1` (INT8 Dyn)** | `16.95M` (+`4.90M`) | `30.315` | `8.25 GMACs` | **`99.81%`** | **`0.23%`** | `319.71 ms` (CPU `B=1`) | `1.00×` |
| **`Nano-Rep-192` FP32 ONNX** | **`1.967M`** (`8.6×`↓) | `7.573` (`4.0×`↓) | **`0.286 GMACs`** (`28.8×`↓) | **`99.35%`** | `0.79%` | **`11.04 ms`** (CPU `B=8`) / `11.24 ms` (`B=1`) | **`28.96×`** (CPU) |
| **`Nano-Rep-192` Tight Selective INT8** | `1.967M` | **`3.219`** (**`9.42×`↓**) | `0.286 GMACs` | **`99.26%`** | `0.84%` | `14.78 ms` (x86 CPU `B=1`) | **`21.64×`** (x86 CPU) |
| **`Nano-Rep-192` Full Static INT8 (PTQ)** | `1.967M` | **`2.351`** (**`12.89×`↓**) | `0.286 GMACs` | `97.55%` (250-val) | `2.42%` | `14.68 ms` (x86 CPU `B=1`) | `21.78×` (x86 CPU) |
| **`Nano-Rep-192` Early-Exit (`58.0%` exit)** | `1.967M` (`1.0M` Stg A) | `2.378` (split) | **`0.214 GMACs`** (Stg A) | **`99.35%`** (`0.00%` drop) | `0.79%` | Conditional Stage B on `42%` lines | `~1.3×` fewer avg MACs |
| **`Nano-Rep-192` GPU FP16 (`B=16`, T4)** | `1.967M` | **`3.833`** (FP16) | `0.286 GMACs` | `99.14%` (250-val) | `0.89%` | **`1.774 ms`** (GPU `B=16`) | **`180.3×`** vs CPU |
| **`Nano-Rep-256` Tight Selective INT8** | `3.754M` (`4.5×`↓) | `5.714` (`4.96` comp) | `0.599 GMACs` (`13.8×`↓) | **`99.31%`** (`66.9%` exit) | `0.80%` | `171 ms` (`NotoSans1`, `100%` exact) | **`10.4×–17.6×`** (CPU) |

**5-Domain Breakdown Across All 2,500 Multi-Font Validation Lines (`v2.2.1` vs `Nano-192` vs `Nano-256`):**

| Visual Domain (`n`) | `v2.2.1` (`30.3 MiB`) | `Nano-192` (`3.2 MiB`) | `Nano-256` (`5.7 MiB`) | `Nano-256` DiacER |
| :--- | :---: | :---: | :---: | :---: |
| `clean_print` (`254`) | `99.97%` | **`99.93%`** | **`99.96%`** | **`0.00%`** |
| `textbook_photo` (`541`) | `99.94%` | **`99.68%`** | **`99.67%`** | **`0.28%`** |
| `signboard_wild` (`381`) | `99.89%` | **`99.63%`** | **`99.55%`** | `0.48%` |
| `newsprint` (`731`) | `99.63%` | `98.99%` | `98.92%` | `1.39%` |
| `mv_subtitle` (`593`) | `99.78%` | `99.05%` | `99.03%` | `1.12%` |

**Ultra-Compact Offline Android Release APKs (`v2.2.1` `56.90 MiB` → `v3.0-nano` `10.50 MiB`):**

| APK Artifact (`arm64-v8a`, 100% Offline) | Total APK | Shrink vs `v2.2.1` | Bundled Models (Comp) | Native Runtime (Comp) | Key Upgrades |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MayekLens-OCR-v2.2.1-arm64-v8a.apk` | `56.90 MiB` | `1.00×` | `37.50 MiB` (`noCompress`) | `17.59 MiB` (uncomp ORT 1.19) | Baseline `MayekFormer-2D` |
| **`MayekLens-OCR-v3.0-nano192-arm64-v8a.apk`** | **`10.50 MiB`** | **`5.42×`↓ (`-46.4 MiB`)** | **`3.39 MiB`** (**`11.06×`↓**) | **`5.52 MiB`** (ORT 1.17.3 + `useLegacyPackaging`) | `Nano-192` Tight INT8 (`2.73 MiB`) + `DBNet` Real INT8 (`0.66 MiB`) + XNNPACK + `O(N)` dark-mode + `B=4` batching + mmap extractor |
| **`MayekLens-OCR-v3.0-nano256-arm64-v8a.apk`** | **`12.73 MiB`** | **`4.47×`↓ (`-44.2 MiB`)** | **`5.62 MiB`** (`6.67×`↓) | **`5.52 MiB`** | `Nano-256` Tight INT8 (`4.96 MiB`, `100.0%` exact `NotoSans1`, `0.00%` clean DiacER) |

**Real-World Field Clippings Head-to-Head (`v2.2.1` `30.31 MiB` vs `Nano-Rep-192` `3.22 MiB` Tight INT8 / `7.57 MiB` FP32 on 2-Core CPU):**

| Real Clipping | Lines | `v2.2.1` Total | `Nano-192` INT8 Total | `Nano-192` FP32 Total | Speedup (INT8 / FP32) | Char Agreement vs `v2.2.1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NotoSans1.jpeg` (`Apun+Unap`) | `7` | `3,013.8 ms` | **`193.4 ms`** | **`167.5 ms`** | **`15.58×` / `18.00×`** | `98.88%` (Line 0 exact `ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ`) |
| `Newspaper1.jpeg` (1-col) | `19` | `6,927.7 ms` | **`394.4 ms`** | **`329.5 ms`** | **`17.57×` / `21.02×`** | `98.47%` (Line 0 exact `ꯂꯗꯥꯈꯇ ꯔꯤꯛꯇꯔ ꯁ꯭ꯀꯦꯜ`) |
| `Newspaper2.jpeg` (3-col) | `59` | `20,385.7 ms` | **`1,477.4 ms`** | **`926.0 ms`** | **`13.80×` / `22.02×`** | `97.29%` (`99.33%` mean conf) |

---

## Engineering Lessons Learned (Redmi Note 8 Pro Field Tests & Nano-Rep Study — `v2.1` -> `Phase 2.3`)

1. **ONNX Export Portability Gotchas (Solved in `v2.1`):**
   - `torch.eye(l, dtype=torch.bool)` emits `EyeLike(9)` with bool dtype, unsupported on ONNX Runtime CPU; precomputing an `eye_tbl` buffer eliminates it cleanly.
   - Precomputed 2D/1D RoPE tables + explicit `MatMul`/`Softmax` attention + `MatMul`-based `SoftBandVerticalRouter` export to opset 17 with `< 1.3e-5` FP32 drift across dynamic widths `[96..768]`.
2. **Preprocessing & Detection Parity (Solved in `v2.1.1`):**
   - Replacing hardcoded `Color.WHITE` padding with rightmost-4-column median-edge RGB padding (`dataset.py:89`) + safe grayscale dark-mode inversion eliminated trailing digit hallucinations completely (`83.10% -> 100.00%`).
   - Switching `ch_PP-OCRv3_det_infer.onnx` to **BGR**, adding 2×2 dilation, merging horizontal fragments BEFORE cropping, and absorbing 45%-overlapping tiny sub-glyph/diacritic islands turned fragmented word slices into unbroken lines (`rathayek` `9 -> 3` lines, `91.51% -> 99.06%`).
   - Mapping overlay boxes via a shared `BitmapUtils.computeFittedCropGeometry()` helper fixed letterbox drift to sub-pixel precision.
3. **Pixel-Gutter Multi-Column Carving, Asymmetric Headroom & Data Realism (Solved in `v2.2.0`):**
   - **Pre-BFS gutter carving:** Box-only XY-cut fails on dense 3-column newsprint because DBNet's own `prob_map` + `2×2` dilation bridges narrow column gutters before BFS. Computing a local ink map via `O(W·H)` 2D integral image and carving verified vertical gutters out of `fg` *before* BFS (while leaving full-width headlines intact) solved 3-column reading order cleanly (`59/59` lines on `Newspaper2.jpeg`). Adding 3 anti-false-split guards (`minGw >= max(11px, 0.014*cspan)`, `>= 45%` active row coverage per column, `>= 3` lines in `>= 2` columns) kept ragged-right 1-column paragraphs at `100.00%` accuracy.
   - **Asymmetric headroom for *Unap* (`ꯨ`):** Over-aggressive `midY` vertical clamping sliced off Meetei Mayek's low *Unap* (`ꯨ`) descenders on tight newsprint. Asymmetric headroom (`padTop=0.24*h`, `padBot=0.28*h`) that never shrinks inside core box bounds plus tight-crop / adjacent-line-peek synthetic training restored *Unap* recall without neighbor bleed.
   - **Legacy-font Latin run splitting & preserved `꯫`:** Splitting `RATHA99` forbidden passthrough chars (`.`, `!`, `0-9`) to `latin_font` while preserving natural mid-line `꯫` (`35.3%` of lines) and `Apun+Unap` minimal pairs (`20.2%`) drove `v2.2` to `99.73%` val accuracy (`0.35%` DiacER) and `0.00%` DiacER on Noto `Apun+Unap`.
   - **Ultra Refine speed:** Tightening `Ultra Refine` to `conf < 0.72` / `maxPasses = 1` with orientation cache reuse (`>= 0.90` conf) cut mobile Ultra latency ~3× while keeping `Fast CTC (Recommended)` as the default.
4. **Empirical Compression & Speedup Findings (`Phase 2.3` `MayekFormer-Nano-Rep` Study):**
   - **Why `v2.2` INT8 was `30.31 MiB` and slower than FP32 on CPU:** Dynamic `MatMul`/`Gemm`-only quantization left `4.79M` Conv weights (`19.2 MiB`, 63% of file size) in FP32 and inserted runtime `DynamicQuantizeLinear` nodes. Replacing the heavy ResNet stem + 6 layers of `4×W'` 2D attention with `RepMobileStem` + `EarlyTriBandRouter` (`4×W' -> W'`) + `O(W')` `Rep1DMixerBlock` cut compute **`28.8×`** (`8.25 -> 0.286 GMACs`) and latency **`28.96×`** on CPU (`319.7 -> 11.04 ms/line`).
   - **Selective Percentile Static QDQ INT8 beats naive full-graph MinMax PTQ:** Naive MinMax quantization of all nodes (`2.35 MiB`, `12.89×` smaller) dropped 250-val accuracy `99.14% -> 97.55%` due to outlier clipping in `stage0`, `Global1DRoPEAttn`, `route_logits`, and `main_ctc`. Protecting just those **9 sensitive nodes** with Percentile calibration recovered **`99.26%` on 2,500 val** (`-0.10%` PTQ delta vs FP32) at **`3.22 MiB` (`9.42×` smaller)**—and `nano_rep_256` (`~3.1M` params) + QAT is the clean path to close the final `0.45%` student-teacher gap (`99.35%` vs `99.81%`).
   - **Horizontal strip packing vs width-bucketed mini-batching:** Cross-domain horizontal strip packing degrades accuracy (`97.55% -> 90.48%`) whenever `IBN2d`, `SqueezeExcite1D`, or `Global1DRoPEAttn` pool across heterogeneous lines (dark UI + light newsprint + yellow MV) on one canvas. Width-bucketed mini-batching (`B=4–16`, now live in `MayekFormerRecognizer.kt` + `OcrEngine.kt`) preserves **100% per-line isolation (`0.00%` accuracy drop)** and reaches **`1.774 ms/line` (`180.3×` vs `v2.2.1` CPU)** on FP16 GPU/accelerator hardware.
   - **Android APK Shrinking Anatomy (`56.90 -> 10.50 MiB`):** Auditing the `v2.2.1` APK revealed `17.59 MiB` of uncompressed `libonnxruntime.so` (AGP `useLegacyPackaging=false`), `37.50 MiB` of uncompressed models (`noCompress`), and `dbnet_ppocrv4_int8.onnx` (`2.36 MiB`) still storing unfolded FP32 `Constant` + `BatchNormalization` ops. Enabling `useLegacyPackaging = true` + `ORT 1.17.3` (`17.59 -> 5.52 MiB`), opset-17 Static INT8 folding on DBNet (`2.36 -> 0.66 MiB` comp), `Nano-192` Tight INT8 (`35.18 -> 2.73 MiB` comp), `resourceConfigurations += "en"`, and `ModelAssetExtractor` (`filesDir` mmap) slashed the standalone offline APK to **`10.50 MiB` (`5.42×` smaller; models `11.06×` smaller)**. Reaching a `<7 MiB` APK requires compiling a custom minimal-op `libonnxruntime.so` (`--minimal_build extended --include_ops_by_config`, shrinking `5.29 -> ~1.3 MiB`).
   - **Why `Nano-192` (`99.35%`) matched `Nano-256` (`99.31%`):** 5-domain evaluation proved both models hit `99.6%–99.96%` on `clean_print`/`textbook_photo`/`signboard_wild`, with the remaining `~0.6%` gap concentrated identically in `newsprint`/`mv_subtitle` — showing a 40K fixed-data ceiling (vs `v2.2.1`'s ~144K cumulative renders) rather than model capacity.
