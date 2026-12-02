# Session Handoff — **MayekLens: Phase 2.2 (`v2.2`) Multi-Column Newspaper Layout, Punctuation/Cheitap & Noto `Apun+Unap` Sprint**

**Last Updated:** 2026-12-02 (Phase 2.1 `v2.1.1` Built & Field-Tested on Redmi Note 8 Pro — `98% conf` on Real Hueiyen Lanpao Newsprint, Sub-Pixel Box Alignment Verified, 4 New Field Findings Root-Caused for `v2.2`)  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Target Device:** Redmi Note 8 Pro (`Helio G90T`, `arm64-v8a`, `6 GB RAM`, `~1 GB` free storage)

---

## 1. Phase 2.1 (`v2.1.1`) Field-Test Summary on Redmi Note 8 Pro

Sideload testing `MayekLens-OCR-v2.1.1-arm64-v8a.apk` (`56.89 MB`) on real physical Hueiyen Lanpao newspaper clippings (`clippings/Newspaper1.jpeg` & `clippings/Newspaper2.jpeg`) and Noto Sans text confirmed huge progress:
- **Sub-pixel box overlay alignment fixed:** Teal boxes now sit directly over every text line (zero upward letterbox float), and `"View result"` pill works cleanly.
- **Single-column Hueiyen Lanpao newsprint (`Newspaper1.jpeg`):** Hit **`98% conf`** with clean, readable Manipuri paragraphs across 15+ dense lines!
- **Colab pre-APK verification:** `43/43 pytest` passing; `100.00%` CharAcc / `0.00%` DiacER on Dark `#000000`, Dark `#121212`, Light `#FFFFFF`, and MV Yellow subtitles; `98.11%–100.00%` across all 4 font families (`Noto`, `Eeyek`, `RATHA99`, `rathayek`).

**4 remaining real-world gaps surfaced in field testing (all 100% root-caused below for Phase 2.2):**

---

## 2. IMMEDIATE PRIORITY FOR NEXT SESSION: Phase 2.2 (`v2.2`) Execution Plan

### Goal 1 (HIGH — Multi-Column Newspaper Layout Detection): Prevent Cross-Column Merging & Read Column-by-Column
- **Observed on `Newspaper2.jpeg` (3-column Hueiyen Lanpao article under a 2-line full-width banner headline):**
  - `DbNetDetector.mergeBoxesIntoLines(maxGapRatio = 1.85f)` bridged across the narrow vertical gutters between Column 1, Column 2, and Column 3, merging all 3 columns into one ultra-wide horizontal line!
  - This caused reading order to scramble across columns (`Col 1 L1 + Col 2 L1 + Col 3 L1`) AND squeezed 70+ chars into `W=768` (3× horizontal compression -> crushed small Cheitaps & punctuation!).
- **Exact Fix (`DbNetDetector.kt`, `MeeteiPostprocessor.kt`, `scripts/verify_mobile_pipeline.py`):**
  1. **Add `columnId: Int = 0` to `TextBox` / `OcrLine`** (with `-1` for full-width top banners, `0..K-1` for body columns left-to-right, `>= 100` for bottom footers).
  2. **2-Stage Banner + Vertical-Gutter XY-Cut (`segmentColumnsAndMergeLines`) BEFORE `mergeBoxesIntoLines`:**
     - **Step A (Banner separation):** Identify wide header/footer lines (e.g., raw boxes or same-row merged groups whose height `>= 1.35 * medianBodyH` OR whose merged width spans `> 0.58 * cropW` across candidate gutters, sitting at the top/bottom of the crop). Keep them as full-width spanning zones (`columnId = -1` / footer).
     - **Step B (1D Vertical Gutter Projection on body boxes):** On remaining body raw boxes, slightly erode horizontal box bounds by `10%` of height (so DBNet unclip doesn't close narrow gutters) and build a 1D horizontal occupancy histogram `occ[0..origW]`.
     - **Step C (Gutter Valley Detection):** Find vertical valleys where `occ[x] <= max(1, 0.12 * estBodyRows)` and valley width `>= max(6px, 0.25 * medianBodyH)`, partitioning the body into `K >= 2` columns (each column width `>= 0.16 * cropW` and containing `>= 3` boxes).
     - **Step D (Per-Column Merging & Reading Order):** Run `mergeBoxesIntoLines()` **strictly within each column** (never bridging across a gutter x-boundary!), then apply `applyMeeteiHeadroom()` within each column. Sort final reading order: `[Top Banners top-to-bottom] -> [Col 0 top-to-bottom] -> [Col 1 top-to-bottom] -> ... -> [Col K-1 top-to-bottom] -> [Bottom Banners]`.
     - **Step E (`MeeteiPostprocessor.kt`):** Respect `columnId` inside `mergeSameRowLines` and `clusterLinesIntoParagraphs` so lines in different columns are NEVER merged and each new column starts cleanly (or flows seamlessly if sentence-continued — test both paragraph break vs sentence continuation on `Newspaper2.jpeg`!).
  3. **Verify on actual `clippings/Newspaper2.jpeg` AND `clippings/Newspaper1.jpeg` on Colab** (render box overlay visualization with color-coded columns!) before touching Gradle.

### Goal 2 (CRITICAL — Missing Cheitaps & Punctuation on Real Prints): Fix 3 Training-Data Gaps in `v2.2`
- **Root causes found in `src/mayek_ocr/data/corpus_builder.py` & `src/mayek_ocr/data/synth_printed.py`:**
  1. **`corpus_builder.py:49` stripped 100% of `꯫` (*Cheikhei*) from natural Wikipedia/FineWeb-2 sentences!**
     `_SENT_SPLIT_RE = re.compile(r"[꯫\n\r\t]+")` threw away every `꯫` in 88% of training data, leaving almost ZERO mid-line `꯫` (extremely common in Hueiyen Lanpao newsprint where sentence 1 ends with `꯫` and sentence 2 starts on the same line!).
  2. **`corpus_builder.py:150-155` ("Mixed punctuation + Cheikhei drill") NEVER actually injected `,`, `.`, `:`, `(`, `)`, `-`, `?`, `!`, `'`, `"`!**
     Real newspapers heavily use datelines (`ꯏꯝꯐꯥꯜ, ꯅꯣꯚꯦꯝꯕꯔ ꯰꯲ (ꯍꯨꯏꯌꯦꯟ):`), decimal numbers (`꯶.꯶`, `꯳꯶꯲.꯳꯴`), comma-separated numbers (`꯴꯳,꯴꯹꯶`), parentheses `(ꯑꯦ.ꯑꯩꯆ.ꯑꯦ.)`, hyphens `-`, and mid-line `꯫`.
  3. **`synth_printed.py:101` (`RATHA99_FORBIDDEN_PASSTHROUGH = tuple("0123456789!.")`) rejected EVERY `RATHA99` training line containing `.` or `!` or ASCII digits**, instead of splitting those punctuation runs to `latin_font` (like Unicode fonts already do in `_split_script_runs`).
  4. **`synth_printed.py:448-460` (`_apply_morph_stroke_weight`):** `3×3` elliptical erosion on 34–38px text can wipe out tiny 2px *Cheitap* dots (`ꯨ`, `ꯪ`, `ꯤ`) and thin punctuation (`,`, `.`, `:`). Restrict erosion to `2×2` max (or lower probability on thin/small fonts).
- **Exact Fix:**
  - Preserve `꯫` in `_extract_lines_from_docs` (split *after* `꯫` keeping it attached, AND randomly concatenate adjacent short sentences so mid-line `꯫` appears in ~25–30% of lines!).
  - Upgrade `generate_rare_orthographic_drills` mode 4 to generate realistic Manipuri newspaper punctuation & dateline patterns (`,`, `.`, `:`, `;`, `(`, `)`, `-`, `?`, `!`, quotes, decimal/comma Meetei digits, mid-line `꯫`).
  - Upgrade `LegacyKeymap` / `_split_script_runs` in `synth_printed.py` so `RATHA99`/`rathayek` lines with `.`, `:`, `,`, `(`, `)`, `-`, ASCII digits render Meetei segments in `RATHA99` and Latin punctuation/decimal dots cleanly via `latin_font` (zero dropped lines, zero tofu!).
  - Add a **high-density Cheitap stress drill** (all 7 vocalic Cheitaps `ꯣ ꯤ ꯥ ꯦ ꯧ ꯨ ꯩ` + `ꯪ` *Nung* + `꯬` *Lum* under degraded newsprint & tight crops).

### Goal 3 (CRITICAL — Noto Sans `Apun Iyek (꯭)` + `Unap (ꯨ)` Near-Invisibility — Exact Reference: `clippings/NotoSans1.jpeg`):
- **Observed directly in `clippings/NotoSans1.jpeg` (Line 1, Word 3: `ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ`):**
  - On `NotoSansMeeteiMayek`, the horizontal *Apun Iyek* (`꯭`) bar under `C1 + C2` (`ꯁ + ꯀ`) passes **directly through the *Unap* (`ꯨ`) mark under `C2` (`ꯀ`)**, leaving only tiny 2–3px notches poking just below the `꯭` bar! (Also note zero-space `/` punctuation in `ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ`.)
  - Because Phase 1 had only `~0.05%` (~25 lines out of 48,000!) containing `C1 + ꯭ + C2 + ꯨ` in Noto Sans — AND `Bitmap.createScaledBitmap(..., true)` bilinear filtering smears those 2–3px teeth — the model drops `ꯨ` (predicting `ꯁ꯭ꯀꯜ` instead of `ꯁ꯭ꯀꯨꯜ`).
- **Exact Fix (2-part: Model + Preprocessing):**
  1. **Targeted Minimal-Pair Drills in `corpus_builder.py`:** Add a dedicated drill category (~3,000 lines, heavily rendered in `NotoSansMeeteiMayek` across all 8 weights + `Eeyek`/`RATHA99`/`rathayek`, both light & dark mode!) specifically contrasting `C1 + ꯭ + C2` vs `C1 + ꯭ + C2 + ꯨ` (and `C1 + ꯭ + C2 + {ꯤ, ꯥ, ꯦ, ꯩ, ꯣ, ꯧ, ꯪ}`), including real Manipuri words (`ꯁ꯭ꯀꯨꯜ`, `ꯄ꯭ꯔꯨꯐ`, `ꯒ꯭ꯔꯨꯞ`, `ꯀ꯭ꯔꯨ`, `ꯇ꯭ꯔꯨ`, `ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ` with zero-space `/`). Visually inspect 4× zoomed HarfBuzz renders on Colab to verify exact glyph collision parity with `clippings/NotoSans1.jpeg`!
  2. **Crisp Downsampling / Micro-Contrast Guard (`MayekFormerRecognizer.kt`):** When shrinking tall crops to `H=64`, preserve those 2–3px bottom *Unap* notches under `꯭` (benchmark area/bicubic or mild 3×3 unsharp mask vs bilinear on Colab!).
  3. **Warm-Start Fine-Tune `v2.2` on Colab T4 (~6–8 epochs from `phase1_v21/best.pt`, ~25 min):** Generate targeted `synth_phase22` (~35K lines mixing balanced 4-font natural lines with preserved `꯫` + punctuation `/` `,` `.` `:` `(` `)` `-` + `Apun+Unap` minimal pairs + heavy Cheitap/newsprint drills), fine-tune with cosine LR `1.5e-4 -> 1e-5`, verify zero regression on `synth_phase1/val` (`>= 99.4%`), **exact `ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ` recognition on `clippings/NotoSans1.jpeg`**, and improved Cheitap + punctuation + 3-column accuracy on `Newspaper1.jpeg` / `Newspaper2.jpeg`, then re-export INT8 ONNX (`mayekformer_ctc_int8.onnx` + `mayekformer_refine_int8.onnx`)!

### Goal 4 (MEDIUM — Tight Newsprint Clamping & Ultra Refine Speed):
- **Tight Vertical Clamping (`DbNetDetector.kt`):** In `applyMeeteiHeadroom`, change `midY + 2` / `midY - 2` to exact `midY` (zero-overlap between consecutive tightly stacked newspaper lines so adjacent line strokes don't bleed into the crop and confuse *Nung* / *Unap*).
- **Ultra Refine Speed (`MayekFormerRecognizer.kt` + `OcrEngine.kt`):**
  - On Redmi Note 8 Pro, user tested with `Ultra Refine` ON (`16.2s` on 17 lines, `30.8s` on 3-col page) because `OcrEngine.kt` skipped the orientation cache when `useUltra == true` AND Ultra ran `2` Transformer passes on every token `< 0.85`.
  - Fix: Tighten Ultra Refine trigger to `confThreshold = 0.72f`, `maxPasses = 1` (cuts Ultra latency ~3× while still refining genuinely uncertain diacritics!), reuse orientation cache when `cached.confidence >= 0.90f` even in Ultra mode, and label `Fast CTC (Recommended)` clearly in `SettingsSheet`.

---

## 3. Current Verified Baseline (`v2.1.1` @ `3c1fb02` / `5451e24`)

### Persisted Google Drive Artifacts (`/content/drive/MyDrive/MayekLens/` on `authuser=3`)
- `checkpoints/phase1_v21/best.pt` (`262.45 MB` — Epoch 14, `99.58%` val acc, warm-start base for `v2.2`)
- `checkpoints/week1_poc/best.pt` (`262.45 MB` — Phase 0 Noto baseline)
- `synth_phase1.tar` (`392.3 MB` — 48K train / 3K val multi-font dataset) + `qa_contact_sheet_phase1.png`
- `releases/mobile_onnx/` (`mayekformer_ctc_int8.onnx` `30.31 MB`, `mayekformer_refine_int8.onnx` `4.87 MB`, `dbnet_ppocrv4_int8.onnx` `2.32 MB`, `vocab_mtei.json`, `onnx_parity_report.json`)
- `releases/MayekLens-OCR-v2.1-arm64-v8a.apk` (`56.89 MB` — initial Phase 2 build)
- `releases/MayekLens-OCR-v2.1.1-arm64-v8a.apk` (`56.89 MB` — Phase 2.1 bug-fix release, field-tested `98% conf` on Hueiyen Lanpao)

### Repo Verification Assets
- `scripts/verify_mobile_pipeline.py` — 1:1 Python mirror of `DbNetDetector.kt` + `MayekFormerRecognizer.kt`
- `tests/` — **43/43 pytest passing** (including `tests/test_mobile_pipeline.py`)
- `clippings/` (local untracked, DO NOT commit blindly) — `Newspaper1.jpeg` (1-col newsprint), `Newspaper2.jpeg` (3-col newsprint + banner), `NotoSans1.jpeg` (dark-mode Noto Sans with `ꯁ꯭ꯀꯨꯜ/ꯀꯣꯂꯦꯖ` `Apun+Unap` collision & `/`), `music1..6.png`

---

## 4. Locked System Constraints & Gotchas

1. **Local Windows `C:` Drive (`~16 GB` free):** Keep `c:\Users\Renn\Documents\Projects\AI\` strictly lightweight (`<5 MB`). NEVER install Android SDK/PyTorch or store checkpoints/APKs locally. Run all training, ONNX export, and Gradle APK builds on Colab (`/content/work/`).
2. **Colab Pro & `colab-mcp`:**
   - Account: `authuser=3`. Persistent Drive: `/content/drive/MyDrive/MayekLens/`.
   - `colab-mcp` `run_code_cell` has a **3-minute MCP timeout**! Always run training and Gradle `assembleRelease` via background `subprocess.Popen` logging to `/content/work/*.log` + `schedule` timer checks.
   - `colab-mcp` has a `1 MB` WebSocket frame limit — never call `get_cells(includeOutputs=True)` on cells with large inline PNG outputs.
3. **Target Phone Constraints (Redmi Note 8 Pro):** Strictly **OCR-only** (no translation / IndicTrans2 weights), `arm64-v8a` only, keep APK `<= 65–80 MB`.

---

## 5. Step-by-Step Execution Plan for Incoming Session (`v2.2`)

1. **Diagnose & Prototype Column Detection in Python First (15 min):**
   - Implement `segment_columns_and_merge_lines()` in `scripts/verify_mobile_pipeline.py` + unit tests in `tests/test_mobile_pipeline.py`.
   - Test on real `Newspaper2.jpeg` (3 columns + 2-line banner) and `Newspaper1.jpeg` (1 column) on Colab to verify exact banner separation, 3-column partitioning, and column-by-column reading order.
   - Visually inspect 4× zoomed Noto Sans `C1+꯭+C2` vs `C1+꯭+C2+ꯨ` renders on Colab to confirm exact HarfBuzz glyph rendering.
2. **Upgrade Synthetic Data Engine & Fine-Tune `MayekFormer-2D v2.2` (~30–40 min on Colab T4):**
   - Fix `corpus_builder.py` (preserve mid-line/end-line `꯫`, add rich newspaper punctuation/datelines/decimals, add heavy Noto `Apun+Unap` & `Apun+Cheitap` minimal-pair drills).
   - Fix `synth_printed.py` (allow `RATHA99`/`rathayek` Latin punctuation/decimal run splitting, guard morph erosion against wiping tiny Cheitaps/punctuation).
   - Generate `synth_phase22` (~35K train / 3K val) and warm-start fine-tune from `phase1_v21/best.pt` for 6–8 epochs on T4 -> save `checkpoints/phase22_v22/best.pt`.
   - Verify **zero regression** on `synth_phase1/val`, **`>= 98%`** on `Apun+Unap` minimal pairs, and improved Cheitap + punctuation accuracy on `Newspaper1.jpeg` / `Newspaper2.jpeg`.
3. **Export `v2.2` INT8 ONNX & Update Android App (`v2.2.0`):**
   - Run `scripts/export_onnx_mobile.py --with-refine` -> copy to `android_app/app/src/main/assets/models/` and Drive `releases/mobile_onnx_v22/`.
   - Port `segmentColumnsAndMergeLines()` + `columnId` + zero-overlap `midY` clamping into `DbNetDetector.kt` & `MeeteiPostprocessor.kt`.
   - Tune `Ultra Refine` (`confThreshold=0.72f`, `maxPasses=1`, cache reuse) and crisp downsampling in `MayekFormerRecognizer.kt` / `OcrEngine.kt`.
   - Bump `versionCode = 3`, `versionName = "2.2.0"`, run `pytest tests/ -v`, build `MayekLens-OCR-v2.2-arm64-v8a.apk` via background Gradle on Colab, save to Drive `releases/`, and hand over for Redmi Note 8 Pro testing!
