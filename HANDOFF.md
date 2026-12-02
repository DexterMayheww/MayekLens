# Session Handoff — **MayekLens: Phase 2.2 (`v2.2.0`) Complete — Ready for Redmi Note 8 Pro Field Testing**

**Last Updated:** 2026-12-03 (Phase 2.2 `v2.2.0` Trained, Parity-Verified, Built & Uploaded to Drive: `MayekLens-OCR-v2.2-arm64-v8a.apk` `56.90 MiB`)  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Target Device:** Redmi Note 8 Pro (`Helio G90T`, `arm64-v8a`, `6 GB RAM`, `~1 GB` free storage)

---

## 1. Phase 2.2 (`v2.2.0`) Release Summary — All 4 Goals Shipped & Verified

### Goal 1 — Multi-Column Newspaper Layout Detection (Zero Cross-Column Merging)
- **Root cause solved:** On 3-column Hueiyen Lanpao clippings (`clippings/Newspaper2.jpeg`), DBNet's own `prob_map` + `2×2` dilation bridged narrow column gutters *before* connected-components BFS, merging all 3 columns into one ultra-wide horizontal line.
- **Implemented 1:1 in Python (`scripts/verify_mobile_pipeline.py`) & pure Kotlin (`DbNetDetector.kt`, `MeeteiPostprocessor.kt`, `OrientationDetector.kt`, `src/mayek_ocr/postprocess.py`):**
  - Pure-Kotlin `O(W·H)` 2D integral-image box-mean background subtraction (`computeLocalInkMap`, zero OpenCV dependency) detects ink equally on light newsprint and dark-mode UI.
  - `detectVerticalGutters()` finds pure-background column gutters with 3 anti-false-positive guards (`minGw >= max(11px, 0.014 * cspan)`, `>= 45%` active vertical text-row coverage per column, and `>= 3` merged lines in `>= 2` body columns).
  - `carveGuttersInFg()` clears verified body gutters inside DBNet's foreground mask **before BFS** while preserving full-width headlines/banners whose ink crosses the gutter.
  - `segmentColumnsAndMergeLines()` assigns `columnId` (`-1` top banners, `0..K-1` body columns left-to-right, `100` bottom footers), merges lines & clamps headroom strictly per zone, and flows mid-sentence column wraps seamlessly in `MeeteiPostprocessor.kt`.
- **Verified on `Newspaper2.jpeg`:** Cleanly separates all **59 lines** (`2` top banner + `19` Col 0 + `19` Col 1 + `19` Col 2) at **`99.30%` mean conf**, while keeping `Newspaper1.jpeg` (`19` lines, 1-col) and all 4 single-column synthetic UI/MV tests at **`100.00%` CharAcc**.

### Goal 2 — Preserved `꯫` (*Cheikhei*), Rich Newspaper Punctuation & Safe Erosion
- **`src/mayek_ocr/data/corpus_builder.py`:** Preserved natural end-line and mid-line `꯫` (`35.3%` of training lines), added Manipuri newspaper datelines (`ꯏꯝꯐꯥꯜ, ꯗꯤꯁꯦꯝꯕꯔ ꯰꯱ (ꯍꯨꯏꯌꯦꯟ):`), decimal/comma Meetei numbers (`꯵.꯵`, `꯳꯵.꯳꯹꯵`, `꯴꯳,꯴꯹꯶`), parentheses, hyphens, quotes, zero-space `/`, and `2.5×` *Unap* (`ꯨ`) stress words.
- **`src/mayek_ocr/data/synth_printed.py`:**
  - Added `LegacyKeymap.split_legacy_runs()` so `RATHA99`/`RATHA`/`rathayek` lines containing `.`, `!`, or ASCII digits split those runs cleanly to `latin_font` (zero dropped lines, zero tofu!).
  - Capped morphological erosion strictly at `2×2` (prob `0.30`) so thin `ꯨ` / `ꯪ` / punctuation strokes are never wiped out.
  - Added tight-crop newsprint vertical padding (`4–12px`, `45%` of newsprint) + adjacent-line border stroke peeks (`35%`) + crisp dark-mode `clean_print` (`22%`).

### Goal 3 — Noto Sans `Apun (꯭)` + `Unap (ꯨ)` Collision & Mipmap Downsampling
- Added `generate_apun_unap_drills()` (`20.2%` of `synth_phase22` train lines contain `Apun+Unap` minimal pairs contrasting `C1+꯭+C2` vs `C1+꯭+C2+ꯨ`, weighted `55%` toward all 8 `NotoSansMeeteiMayek` weights + `45%` across `Eeyek`/`RATHA99`/`rathayek`).
- Added progressive `2×` mipmap halving in `MayekFormerRecognizer.kt` when downsampling tall crops (`> 2× targetH`) to preserve 2–3px *Unap* notches under `꯭`.

### Goal 4 — Safe Asymmetric Diacritic Headroom & 3× Faster Ultra Refine
- **`DbNetDetector.kt`:** Asymmetric headroom (`padTop = 0.24*h`, `padBot = 0.28*h` for *Unap* `ꯨ`), never clipping core box bounds while capping extra bleed on tightly stacked lines.
- **`MayekFormerRecognizer.kt` + `OcrEngine.kt` + `OcrSheets.kt`:** Tightened Ultra Refine to `confThreshold = 0.72f`, `maxPasses = 1`, reused orientation cache when `cached.confidence >= 0.90f` even in Ultra mode, labeled `Fast CTC (Recommended)`, and bumped `versionCode = 3`, `versionName = "2.2.0"`.

---

## 2. Verified `v2.2.0` Benchmarks (Colab T4 + INT8 ONNX)

| Benchmark | Result |
|---|---|
| `pytest tests/ -v` | **`47/47` passed** (`10.63s`) |
| `MayekFormer-2D v2.2` fine-tune (7 epochs from `phase1_v21/best.pt`, `34K` train / `2.5K` val) | **CTC `99.71%`** (`DiacER = 0.35%`) \| **Ultra `99.73%`** |
| ONNX INT8 vs PyTorch FP32 parity (`250` val samples, all 5 buckets + Refine) | **`100.00%` exact string agreement** (`cer_delta = 0.0`, `99.84%` CharAcc) |
| Zero-regression check on `synth_phase1/val` (`n=300`) | **`99.65%` CharAcc** (`0.43%` DiacER) |
| Noto Sans `Apun+Unap` minimal pairs (Regular/Medium/Bold, Light & Dark) | **`0.00%` DiacER** (100% *Apun+Unap* vs *Apun-only* discrimination) |
| Synthetic UI & MV (`Dark #000000`, `Dark #121212`, `Light #FFFFFF`, `MV Yellow Sub`) | **`100.00%` CharAcc / `0.00%` DiacER** (`6/6` boxes on all 4) |
| Real `clippings/NotoSans1.jpeg` | **`99.93%` conf** — `100%` exact on all 6 lines incl. `ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ ꯇꯝꯐꯝꯁꯪꯁꯤꯡꯗ` |
| Real `clippings/Newspaper1.jpeg` (1-col Hueiyen Lanpao) | **`99.52%` conf** (`19/19` lines, mid-line `꯫`, decimals `꯵.꯵`/`꯸.꯱꯸`/`꯷꯶.꯴꯸꯶`, `ꯨ` restored) |
| Real `clippings/Newspaper2.jpeg` (3-col Hueiyen Lanpao + 2-line banner) | **`99.30%` conf** (`59/59` lines: `2` banner + `19` Col 0 + `19` Col 1 + `19` Col 2) |

---

## 3. Persisted Google Drive Artifacts (`/content/drive/MyDrive/MayekLens/` on `authuser=3`)

- **`releases/MayekLens-OCR-v2.2-arm64-v8a.apk`** (`56.90 MiB` — **NEW Phase 2.2 release APK for Redmi Note 8 Pro**)
- `releases/mobile_onnx_v22/` (`mayekformer_ctc_int8.onnx` `30.31 MiB`, `mayekformer_refine_int8.onnx` `4.87 MiB`, `dbnet_ppocrv4_int8.onnx` `2.32 MiB`, `vocab_mtei.json`, `onnx_parity_report.json`)
- `checkpoints/phase22_v22/best.pt` (`262.45 MB` — Epoch 7, `99.73%` val acc) + `history.json`
- `qa_contact_sheet_phase22.png`
- Prior baselines preserved: `checkpoints/phase1_v21/best.pt`, `releases/MayekLens-OCR-v2.1.1-arm64-v8a.apk`, `synth_phase1.tar`

---

## 4. Next Steps (Field Testing & Phase 3 Ideas)

1. **Sideload & Field-Test `MayekLens-OCR-v2.2-arm64-v8a.apk` on Redmi Note 8 Pro:**
   - Test `Newspaper2.jpeg` (verify 3-column column-by-column reading order + 2-line headline separation + seamless mid-sentence column wrap).
   - Test `Newspaper1.jpeg` (verify mid-line `꯫`, decimals, and restored `ꯨ` *Unap*).
   - Test `NotoSans1.jpeg` (verify exact `ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ ꯇꯝꯐꯝꯁꯪꯁꯤꯡꯗ` and dark-mode auto-inversion).
   - Verify Fast CTC latency vs new Ultra Refine (`confThreshold=0.72f`, `maxPasses=1`, cache reuse).
2. **Optional Phase 2.3 / Phase 3 follow-ups (only if field testing surfaces new gaps):**
   - Collect 50–100 verified real phone-camera crops (`real_crops/` TSV) from Sangai Express / Poknapham / Hueiyen Lanpao for 30/70 real+synth fine-tuning if any unseen print font appears.
   - Handwriting Phase 3 (30+ writer synthetic handwriting + real notebook crops with `use_tps=true`).

---

## 5. Locked System Constraints & Gotchas

1. **Local Windows `C:` Drive (`~16 GB` free):** Keep `c:\Users\Renn\Documents\Projects\AI\` strictly lightweight (`<5 MB`). Run all training, ONNX export, and Gradle APK builds on Colab (`/content/work/`). Never commit `clippings/`.
2. **Colab Pro & `colab-mcp`:** Account `authuser=3`. Always run long jobs (synth gen, training, Gradle `assembleRelease`) via background `subprocess.Popen` + `schedule` timer (3-min MCP timeout). Never call `get_cells(includeOutputs=True)` on cells with large inline images (`1 MB` WebSocket frame limit).
3. **Target Phone Constraints (Redmi Note 8 Pro):** Strictly **OCR-only**, `arm64-v8a` only, keep APK `<= 65–80 MB`.
