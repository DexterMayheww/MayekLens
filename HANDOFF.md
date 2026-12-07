# Session Handoff — **MayekLens: HoD Technical Paper & Visual Showcase Sprint**

**Last Updated:** 2026-12-08 (Phase 2.3 `MayekFormer-Nano-Rep` Empirical Compression & Speedup Study Completed + `docs/metrics_archive.json` Synced)  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Latest Shipped Full APK (Google Drive):** `/content/drive/MyDrive/MayekLens/releases/MayekLens-OCR-v2.2.1-arm64-v8a.apk` (`56.90 MiB`)  
**New Ultra-Compact v3.0-Nano APKs (Google Drive):**
- `/content/drive/MyDrive/MayekLens/releases/MayekLens-OCR-v3.0-nano192-arm64-v8a.apk` (**`10.50 MiB`**, **`5.42×` smaller**, models **`3.39 MiB` / `11.06×` smaller**, `15–22×` faster CPU, `99.35%` val)
- `/content/drive/MyDrive/MayekLens/releases/MayekLens-OCR-v3.0-nano256-arm64-v8a.apk` (**`12.73 MiB`**, **`4.47×` smaller**, `100.00%` exact on `NotoSans1.jpeg`, `0.00%` clean DiacER)

---

## 1. IMMEDIATE MISSION FOR NEXT SESSION: Write an Engaging Technical Paper / Showcase Report for the HoD (NIELIT Imphal)

The user wants to author a **polished, engaging, visually rich technical paper / institutional showcase report** to present to the **Head of Department (HoD) at NIELIT Imphal** (and optionally the Executive Director / faculty panel).

### Goals & Tone
- **Engaging yet deeply technical:** Not a dry template — combine a compelling narrative hook (Manipur's 2021–2031 statutory transition to Meetei Mayek + global AI "script blindness" + NIELIT Imphal's opportunity to own Manipur's flagship Vision/Lens AI project) with full first-principles technical rigor (architecture equations, 3-slot Unicode grammar, legacy-font keymap engineering, pure-Kotlin integral-image multi-column layout algorithm, ONNX INT8 quantization parity, and verified field benchmarks).
- **Rich with publication-grade charts, graphs, and visual proof exhibits:** Every single number must come directly from our verified archive in `docs/metrics_archive.json` (zero fabricated numbers!) and real clipping exhibits.
- **Covers BOTH what has already been engineered & proven (`Phase 0 -> Phase 2.2 / v2.2.0`) AND the structured roadmap ahead (`Phase 3–5`)** plus the concrete institutional ask (campus handwriting sheet drive, IndiaAI Lab / STPI OctaNE alignment).

### Recommended First Step on Turn 1
Before writing/rendering the final artifact, ask the user 2 brief clarifying questions (via `ask_question` or concise text):
1. **Output Format:**
   - *(Recommended)* **Print-ready Bespoke Editorial HTML + Auto-Exported PDF** (high-DPI 300-DPI matplotlib/SVG charts + embedded real clipping proof strips + crisp academic typography + KaTeX math; renders cleanly to PDF via Chrome headless / Colab WeasyPrint without bloating local `C:`).
   - **LaTeX (`.tex` + compiled PDF on Colab)** (IEEE/ACL two-column conference style).
   - **Markdown + High-DPI Figures (`docs/hod_paper/`)** (for GitHub/Notion/Docs import).
2. **Metadata Details:** Student Name, Roll Number, Department, HoD Name, and Faculty Mentor Name (or leave clean bracketed placeholders `[...]` to fill in before printing).

---

## 2. Complete Verified Data & Visual Asset Inventory (Ready to Use Immediately)

### A. Quantitative Metrics Archive (Local — Zero Guessing!)
- **`docs/metrics_archive.json` (`25.8 KB`)** — Single source of truth exported directly from Colab Drive checkpoints & verification logs:
  - `training_histories.phase0_week1_poc`: Full **12-epoch** training loss, CTC/Ultra CER, CharAcc, WER, `1-NED`, DiacER (`11.07% -> 99.99%` Noto baseline).
  - `training_histories.phase1_v21`: Full **14-epoch** multi-font warm-start curves (`96.16% -> 99.58%` across 4 font families, 48K train / 3K val).
  - `training_histories.phase22_v22`: Full **7-epoch** Phase 2.2 curves (`99.43% -> 99.73%` Ultra / `99.71%` CTC, `DiacER = 0.35%` on 34K train / 2.5K val with `35.3%` `꯫` and `20.2%` `Apun+Unap`).
  - `profile_benchmarks_phase0_vs_phase1_3000val`: Exact 5-domain breakdown (`clean_print`, `textbook_photo`, `signboard_wild`, `newsprint`, `mv_subtitle`) showing `+29.25%` overall (`+37.47%` newsprint, `+40.47%` MV subtitle).
  - `onnx_parity_v21` & `onnx_parity_v22`: All 5 dynamic width buckets (`128, 256, 384, 512, 768`) + `refine` cosine sim, FP32 max error (`< 1.3e-5`), CPU ms, file sizes (`262.45 -> 64.90 -> 30.31 MiB`), and `val_parity` (`100.00%` exact string agreement, `cer_delta = 0.0`, `99.84%` CharAcc on 250 samples).
  - `mobile_pipeline_ab_scenarios`: `v2.1.0` vs `v2.1.1` vs `v2.2.0` across `Dark #000000`, `Dark #121212`, `Light #FFFFFF`, and `MV Yellow Subtitle` (`83.10% -> 100.00%` CharAcc; `45.61% -> 0.00%` DiacER).
  - `v22_verification_summary`: `47/47 pytest`, `99.65%` zero-regression on `synth_phase1/val`, `0.00%` DiacER on Noto `Apun+Unap` minimal pairs, `20.4%` latency speedup from dynamic mult-of-32 widths (`298.4 -> 237.6 ms`), and real clipping scores (`NotoSans1.jpeg: 99.93%`, `Newspaper1.jpeg: 99.52%`, `Newspaper2.jpeg: 99.30%` across `59` lines = `2` banners + `19/19/19` 3 columns).
  - `nano_rep_192_empirical_benchmark`: Full 18-epoch teacher-student distillation (`v2.2.1` -> `MayekFormer-Nano-Rep-192`, `54/54 pytest`, `1.967M` fused params, `0.286 GMACs` = `28.8×` fewer MACs, Rep-fusion `max_err = 1.335e-5`, `3.22 MiB` Tight Selective Static INT8 = `9.42×` smaller at `99.26%` / `99.35%` FP32 on 2,500 val, `2.35 MiB` full static = `12.89×` smaller, `28.96×` CPU speedup `319.7 -> 11.04 ms/line`, `180.3×` GPU FP16 `B=16` speedup `1.774 ms/line`, `58.0%` Orthotactic-FSM early-exit rate with `0.00%` accuracy drop, and real clippings `Newspaper2.jpeg` 59 lines in `0.93s` FP32 / `1.48s` INT8 vs `20.39s` for `v2.2.1`).

### B. Technical Source Documents (Local)
- `docs/ARCHITECTURE_AND_PHASE0_BLUEPRINT.md` — First-principles architecture specification, full 56-char Meetei Mayek Unicode tables (`U+ABC0–U+ABFF`), 3-slot factorization, `MayekAxialMixer` (`3×3` + `3×1` + `1×5` DWConv + Anisotropic 2D-RoPE), `SoftBandVerticalRouter` + TriBand Cross-Gating, `OrthoRefine-2D`, multi-task loss formulation, ArUco 56-char A4 handwriting sheet pipeline, and Stage 1–3 Dual-Head EMA plan.
- `docs/MOBILE_OCR_AND_TRAINING_ROADMAP.md` — Full `Phase 0 -> Phase 2.2` milestone history, hardware constraints, benchmark tables, and Redmi Note 8 Pro field-test engineering lessons.
- `docs/hod_proposal_brief.md` — 1-page institutional brief & NIELIT Imphal strategic positioning vs IIIT Manipur (*ISHAAN* MT) & NIT Manipur (TTS).
- `research/meiteilon-fyp-research.md` — Full literature & gap audit (Manipur Official Language Amendment Act 2021, ICML 2026 GlobalSouthML Maiti et al., WMT 2026 Singh et al., IndicPhotoOCR, EasyOCR/Google Lens/Surya gaps, IndicTrans2 9× BPCC imbalance).

### C. Real Visual Exhibits (Local & Google Drive)
- **Local untracked (`clippings/` — DO NOT commit raw photos to public GitHub without explicit permission):**
  - `clippings/Newspaper1.jpeg` — Real physical 1-column Hueiyen Lanpao newsprint clipping (`1577×2412`)
  - `clippings/Newspaper2.jpeg` — Real physical 3-column Hueiyen Lanpao article + 2-line banner (`2856×2413`)
  - `clippings/NotoSans1.jpeg` — Real dark-mode Android Noto Sans screenshot with `ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ` `Apun+Unap` collision (`1080×558`)
- **Google Drive (`/content/drive/MyDrive/MayekLens/` — accessible via `gdrive` CLI OR Colab):**
  - `clippings/debug_newspaper2_v22_ink.jpg` — **Flagship visual exhibit:** color-coded 3-column + 2-banner detection overlay on real `Newspaper2.jpeg` (Red banners, Green Col 0, Blue Col 1, Orange Col 2, Magenta pixel gutters!)
  - `clippings/debug_phase22_renders_v2.png` — Multi-font synthetic renders (`RATHA99` newsprint with decimals & mid-line `꯫`, dark/light Noto `Apun+Unap`, Eeyek)
  - `clippings/debug_noto_apun_unap.png` — 4× zoomed HarfBuzz Noto Sans `Apun (꯭)` + `Unap (ꯨ)` vs `Apun`-only glyph collision comparison
  - `qa_contact_sheet_phase22.png` & `qa_contact_sheet_phase1.png` — Full synthetic dataset QA contact sheets

---

## 3. Recommended Paper Blueprint (9 Sections + 7 High-Impact Figures)

### Proposed Title
> **MayekLens: Script-Native 2D Multi-Column Meetei Mayek OCR and Offline Edge Deployment on Consumer Smartphones**  
> *An Institutional R&D Progress Report & Roadmap for NIELIT Imphal (2026–2027)*

### Section-by-Section Outline
1. **Executive Summary & Visual Hook:** Key KPI callout strip (`99.73%` val acc · `0.35%` DiacER · `100.00%` INT8 parity · `56.90 MiB` offline APK · `59/59` 3-col Hueiyen Lanpao lines · `47/47` tests) + 2-paragraph narrative overview.
2. **Motivation, Policy Mandate & The Global OCR Gap:** Manipur Official Language (Amendment) Act, 2021 (March 2031 deadline), ICML 2026 *zero-shot script blindness* (Maiti et al.), WMT 2026 MT deficit (Singh et al.), failure table of Google Lens / IndicPhotoOCR / EasyOCR / PaddleOCR / Tesseract, and **NIELIT Imphal's institutional white space** (complementing IIIT Manipur's MT & NIT Manipur's TTS, aligned with NIELIT's Image Processing, IndiaAI Lab, and STPI OctaNE AR/VR CoE).
3. **Orthographic Analysis of Meetei Mayek (`U+ABC0–U+ABFF`):** 56 native codepoints (27 *Mapi*, 8 *Lonsum*, 7 vocalic *Cheitap*, *Nung* `ꯪ`, *Cheikhei* `꯫`, *Lum* `꯬`, *Apun* `꯭`, 10 *Cheishing* digits), lossless 3-slot orthographic factorization `(Base, Cheitap, Modifier)`, formal orthotactic FSM rules, and why 1D Latin CRNNs destroy above/below diacritics & spanning *Apun* underlines.
4. **Custom Architecture — `MayekFormer-2D v2.2` (`21.85M` params):** Full architectural breakdown (`IBN` multi-scale 2D stem preserving `H'=4` vertical rows -> 6-layer `MayekAxialMixer` with `3×3`/`3×1`/`1×5` DWConv + Anisotropic 2D-RoPE -> `SoftBandVerticalRouter` + Tri-Band Cross-Gating -> Dual-Head Fast-CTC `16.95M` + `OrthoRefine-2D` `4.90M` non-autoregressive cross-attention refiner -> multi-task loss with diacritic upweighting + GRL domain adaptation).
5. **Multi-Font & Legacy-Keymap Synthetic Data Engine:** Real-world Manipur font ecosystem (`NotoSansMeeteiMayek` 8 weights, SIL `Eeyek`, audited 56-char Hueiyen Lanpao `RATHA99`/`RATHA` & `rathayek` legacy keymaps with Latin decimal/punctuation run splitting), preserved mid-line `꯫` (`35.3%`), 5 domain compositors (`clean_print`, `textbook_photo`, `signboard_wild`, `newsprint` with tight-crop & neighbor-line peeks, `mv_subtitle`), and targeted `Apun+Unap` minimal-pair drills (`20.2%`).
6. **Edge Engineering & Pure-Kotlin Multi-Column Android App (`v2.2.0`):**
   - ONNX opset-17 portability fixes (precomputed RoPE & `eye_tbl` buffers, explicit MatMul attention) + selective Dynamic `QUInt8` quantization (keeping IBN conv stem FP32 -> `30.31 + 4.87 MiB`, `100.00%` exact string parity).
   - **Pure-Kotlin `O(W·H)` Integral-Image Multi-Column Newspaper Engine:** Why raw-box XY-cut failed on DBNet's dilated prob maps, how pre-BFS row-aware gutter carving works with zero OpenCV, the 3 anti-false-split guards, asymmetric *Unap*-safe headroom, `2×` mipmap downsampling, median-edge padding + safe dark-mode auto-inversion, and `3×` faster Ultra Refine (`conf<0.72`, `maxPasses=1`, cache reuse).
7. **Experimental Evaluation & Ablation Study (Charts 1–4):**
   - Training convergence across 3 generations (`Phase 0 -> 1 -> 2.2`)
   - Multi-font generalization leap (`+29.25%` overall, `+37.47%` newsprint, `+40.47%` MV subtitle)
   - PyTorch FP32 vs ONNX INT8 parity & dynamic-width latency scaling (`-20.4%` latency, `0.0%` CER delta)
   - On-device pipeline A/B ablation (`v2.1.0 -> v2.1.1 -> v2.2.0`: `45.61% -> 0.00%` DiacER)
8. **Real-World Field Exhibits (Redmi Note 8 Pro & Hueiyen Lanpao Clippings):** Visual showcase + transcribed excerpts from `Newspaper2.jpeg` (3-col + 2-banner, 59 lines, `99.30%` conf), `Newspaper1.jpeg` (1-col with mid-line `꯫` & decimals, `99.52%` conf), and `NotoSans1.jpeg` (`99.93%` conf, exact `ꯁ꯭ꯀꯨꯜ/ꯃꯍꯩ` `Apun+Unap` fix).
9. **Phase 3–5 Roadmap & Institutional Partnership Ask (Chart 7):** Campus 56-char ArUco handwriting sheet collection drive (`30–50+` student writers), NIELIT Imphal Benchmark curation, Stage 2–3 Dual-Head EMA semi-supervised handwriting training, `CRNN`/`SVTR-Tiny` ablations, `IndicTrans2` (`9×` `Aksharamukha` bridge) & `Qwen3.5-4B` AR translation layer, and ICDAR/ACL/ICML workshop publication plan.

### Recommended 7 Charts & Visual Exhibits to Generate
1. **Fig 1 (Architecture & Pipeline Diagram):** Crisp vector SVG/diagram of the end-to-end `MayekLens v2.2.0` mobile pipeline & `MayekFormer-2D` internals.
2. **Fig 2 (Training Convergence Curves):** Multi-panel plot of Epoch vs `CharAcc (%)` and `DiacER (%)` across `Phase 0` (12 ep), `Phase 1 v2.1` (14 ep), and `Phase 2.2 v2.2` (7 ep) directly from `docs/metrics_archive.json`.
3. **Fig 3 (Multi-Domain Generalization Leap):** Grouped horizontal bar chart comparing Phase 0 vs Phase 1 `v2.1` across all 5 visual profiles (`clean_print`, `textbook_photo`, `signboard_wild`, `newsprint`, `mv_subtitle`).
4. **Fig 4 (Compression vs Accuracy & Latency Scaling):** Dual-panel chart — (a) Model footprint reduction (`262.45 -> 64.90 -> 30.31 MiB`) with `100.0%` exact parity callout; (b) CPU latency across dynamic width buckets `128..768px` (`FP32` vs `INT8` + Dynamic-32 `-20.4%` speedup).
5. **Fig 5 (Pipeline Engineering Ablation `v2.1.0 -> v2.2.0`):** Paired accuracy & DiacER drop across `Dark #000000`, `Dark #121212`, `Light #FFFFFF`, and `MV Yellow Sub`.
6. **Fig 6 (Real-World Visual Proof Gallery):** Embedded `debug_newspaper2_v22_ink.jpg` (3-column + banner overlay) + `debug_phase22_renders_v2.png` + `debug_noto_apun_unap.png` with callout annotations and verified Unicode transcripts.
7. **Fig 7 (7-Month Roadmap Gantt / Timeline):** Clean visual timeline distinguishing **Completed (`Phase 0–2.2`)** from **Upcoming (`Phase 3A–5`)**.

---

## 4. Locked Environment Constraints (Reminder for Next Session)

1. **Local Windows `C:` Drive (`~16 GB` free):** Do **NOT** install heavy TeX Live / MiKTeX / PyTorch / Chromium distributions locally. Generate matplotlib charts either via lightweight Python if installed, pure SVG/HTML charts (Chart.js / inline SVG), or on Colab Pro + download via `gdrive` CLI (already authenticated as `lairenjamregal@gmail.com`!).
2. **Public Repo Hygiene:** Never commit untracked raw photos from `clippings/` directly to GitHub unless the user explicitly approves publishing them; keep generated paper deliverables cleanly organized (e.g., `docs/hod_paper/` or Google Drive `/content/drive/MyDrive/MayekLens/hod_paper/`).
3. **Zero Fabricated Metrics:** Always read exact numbers from `docs/metrics_archive.json` and `docs/MOBILE_OCR_AND_TRAINING_ROADMAP.md`.
