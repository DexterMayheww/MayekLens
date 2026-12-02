# Architecture & Phase 0 Blueprint — **MayekFormer-2D**: Next-Gen Script-Native Meetei Mayek OCR

> [!NOTE]
> **Document Role (Archived Master Technical Blueprint for Thesis / Project Submission):**  
> This document preserves the complete original first-principles architectural design, 56-character Meetei Mayek Unicode specification, tensor flow, loss formulation, 3-stage training + Dual-Head EMA semi-supervised plan, and component breakdown.  
> - **Milestone 0 / Core Architecture Status:** **COMPLETED** (`01d39f8`, `99.99%` val Char Acc on `NotoSansMeeteiMayek`).  
> - **Latest Shipped Release (`v2.2.0`):** Multi-font (`Noto`/`Eeyek`/`RATHA99`/`rathayek`) `MayekFormer-2D v2.2` (`99.73%` val acc, `0.35%` DiacER, `100.00%` INT8 ONNX parity) + pure-Kotlin integral-image multi-column newspaper layout engine + offline `MayekLens-OCR-v2.2-arm64-v8a.apk` (`56.90 MiB`, `47/47 pytest`).  
> - **Active Roadmap & Metrics Archive:** See [MOBILE_OCR_AND_TRAINING_ROADMAP.md](MOBILE_OCR_AND_TRAINING_ROADMAP.md), [metrics_archive.json](metrics_archive.json), [hod_proposal_brief.md](hod_proposal_brief.md), and [../HANDOFF.md](../HANDOFF.md).

## Goal Description

Build the strongest open, end-to-end **Meetei Mayek OCR engine** across **printed textbooks/documents (`>=95%` Character Accuracy)**, **wild camera photos/signboards (`>=90%` Character Accuracy)**, and **unseen legible handwriting (`>=90%` Character Accuracy)** for a NIELIT Imphal 7th–8th Semester B.Tech Final-Year Project (~7-month runway: Dec 2026 – June/July 2027).

Phase 1 focuses exclusively on achieving state-of-the-art Meetei Mayek OCR + dual-script routing (`mni_Mtei` custom + `mni_Beng`/`en` pretrained), architected cleanly so Phase 2 (post-trained `IndicTrans2` / `Qwen3.5-4B` VLM ablation + Google Lens AR-overlay mobile/web app) plugs directly on top.

Rather than reusing generic 1D Latin OCR pipelines (`CRNN`, vanilla `SVTR`, or single-character CNNs), this plan introduces **MayekFormer-2D** — a custom ~20M-parameter architecture built from first principles around the 2D orthographic geometry of Meetei Mayek (`U+ABC0–U+ABFF`), trained with **30+ custom handwritten fonts**, **real notebook/textbook fine-tuning**, and **Dual-Head Agreement EMA Semi-Supervised Learning** entirely on **Google Colab Pro + Google Drive**.

---

## Locked Project Constraints & Handoff Context (For Execution Agent)

> [!IMPORTANT]
> **Storage Constraint (CRITICAL — Almost Zero Free Space on Local Windows PC):**
> - Local workspace (`c:\Users\Renn\Documents\Projects\AI\`) MUST contain **ONLY lightweight source code, YAML configs, unit tests, small synthetic sample fixtures (<2 MB), and Colab notebooks (<5 MB total)**.
> - **NEVER** download datasets (`wikimedia/wikipedia`, `PMC9679442`, `Mendeley`, `MWirelabs`), generate bulk synthetic image shards, install multi-GB CUDA PyTorch locally, or save checkpoints to `C:\`.
> - All datasets, 30+ handwritten font sheets/TTFs, synthetic WebDataset `.tar` shards, KenLM binaries, real photos, and checkpoints live exclusively on **Google Drive (`/content/drive/MyDrive/MayekLens/`)** and Colab Pro's ephemeral NVMe (`/content/work/`).

> [!IMPORTANT]
> **Timeline & Scope (7 Months — 7th Sem Dec 2026 to Final Submission ~June/July 2027):**
> - **Week 1 (Milestone 0 — HoD Institutional Approval Sprint, Days 1–7):** Build a **live, testable PoC** to pitch to the NIELIT Imphal HoD for approval as a **bigger institutional/R&D project** (not just a standard FYP):
>   1. **Colab-Hosted Live Lens PoC (`demo/hod_poc_app.py`, Gradio share link):** Fast 2-hour L4 synthetic-trained `MayekFormer-2D` v0.1 (20K–30K printed/photo lines) + line detector + off-the-shelf `IndicTrans2` preview + **in-place translation overlay**, paired with a side-by-side **"Why Google Lens / Tesseract / EasyOCR Fail"** panel on real Imphal photos.
>   2. **Tangible Data-Engine Demo:** Printable **56-char ArUco A4 Handwriting Sheet** (`scripts/generate_font_sheet.py`) + live `sheet_to_font.py` extraction demo (hand a printed sheet to the HoD, photograph it, watch all 56 glyphs extract in seconds).
>   3. **HoD Institutional Pitch Deck / Brief (`docs/hod_proposal_brief.md`):** Highlights the 2021–2031 Manipur Official Language Act, ICML 2026 & WMT 2026 gaps, `IndicPhotoOCR`'s missing Meitei support, and how **NIELIT Imphal** can own Manipur's flagship Meetei Mayek Vision/Lens R&D project (complementing IIIT Manipur's ISHAAN MT & NIT Manipur's TTS, aligned with NIELIT Imphal's Image Processing / IndiaAI Lab / STPI OctaNE AR-VR CoE).
> - **Month 1 (Dec 2026):** Finish full codebase & unit tests locally, collect **30+ handwritten font sheets** via `sheet_to_font.py`, build full 3-layer synthetic data engine on Colab Pro + Drive.
> - **Month 2 (Jan 2027):** Train Stage 1 (`MayekFormer-2D` + `CRNN`/`SVTR-Tiny` baselines) on 250K–300K synthetic lines on Colab Pro L4; verify Gate 1 printed/zero-shot metrics.
> - **Month 3 (Feb 2027):** Photograph & transcribe real anchor set (~1,200–1,500 lines from 30–40 notebooks + ~400 textbook/signboard lines + 500 unseen-writer test lines); run Stage 2 real fine-tuning + Stage 3 EMA semi-supervised self-training on 3,000–8,000 unlabeled notebook/textbook lines.
> - **Month 4 (Mar 2027):** Train oriented full-image detector (`YOLOv11-OBB`) + tiny script router (`MobileNetV3-Small`) + integrate `mni_Beng` (`IndicPhotoOCR`/`EasyOCR as`) & `en` fallbacks; lock Phase 1 OCR benchmarks (`>=95%` printed, `>=90%` unseen handwriting).
> - **Months 5–6 (Apr–May 2027 — Phase 2, Separate Plan):** Post-train `IndicTrans2` (using `Aksharamukha` 9× `mni_Beng -> mni_Mtei` bridge + OCR noise) & `Qwen3.5-4B` BF16 LoRA ablation on L4; build live/photo Google Lens AR-overlay app + optional Read Aloud button.
> - **Month 7 (June 2027):** Final ablations, NIELIT Imphal thesis report, research paper draft (ACL/ICDAR/ICML workshop style), and viva demo hardening.

---

## Why Standard OCR Underperforms on Meetei Mayek (First-Principles Design)

| Standard OCR Flaw | Why It Hurts Meetei Mayek Specifically | Our Architectural Fix in **MayekFormer-2D** |
| :--- | :--- | :--- |
| **Early `H -> 1` vertical pooling** (`CRNN`, vanilla `SVTR`) | Destroys vertical separation between base *Mapi Mayek* letters and above/below *Cheitap* vowel signs (`U+ABE3–U+ABEA`), *Lum* (`U+ABEC`), and *Apun* (`U+ABED`). | **`H=64 -> H'=4` Stem + Soft-Band Vertical Attention Router (`4 -> 3` dynamic Top/Core/Bottom bands)** + **`MayekAxialMixer` (`3×3` + `3×1` *Cheitap* + `1×5` *Apun* DWConvs)** + **Anisotropic 2D-RoPE** + **TriBand Cross-Gating**. |
| **Fixed-size resizing (`32×128`)** | Crushes long notebook/textbook lines and blurs small diacritics; distorts aspect ratios. | **Multi-Size Aspect-Preserving Bucketing (`H=64`, dynamic `W` up to `768`)** + **Zero-Init Residual TPS Rectifier** (`alpha: 0 -> 1` identity warmup) for curved pages & skewed photos. |
| **Writer & domain overfitting** (10× real-world CER jump) | Models memorize clean font stroke widths or specific training writers' slant/paper texture. | **30+ Real-Writer DIY Fonts + Elastic Warp** + **Instance-Batch Dual Norm (IBN) Stem** + training-only **Gradient Reversal (GRL) Writer/Domain Adversarial Head** (0 inference cost). |
| **Weak gradient on tiny diacritics** | Large base consonants dominate flat CTC loss; faint handwritten *Cheitap*/*Apun* marks get dropped. | **3-Slot Orthographic Factorized Auxiliary Head** (`Base` + `Cheitap` + `Modifier`) wired with learned TriBand gates (covering both above/below and post-base side vowels). |
| **CTC independence vs. AR slowness / word-length limits** | Pure CTC misses Manipuri orthotactics; pure AR Transformers (`TrOCR`) hallucinate; vanilla word-level PARSeq (`max_len≈32`) breaks on 100-char full lines. | **Dual-Head Architecture:** Fast Orthographic CTC (`<8 ms/line` for live camera) + **`OrthoRefine-2D` (1D/2D-RoPE Non-Autoregressive Denoising + Bidirectional Cross-Attention Refiner)** querying the uncollapsed `4×W'` grid on arbitrary line lengths. |
| **Manual transcription bottleneck on 100 notebooks** | Hand-transcribing 100 notebooks (~15,000 lines) is infeasible solo. | **Dual-Head Agreement EMA Semi-Supervised Learning:** Transcribe ~1,500 lines manually, then auto-label thousands of extra real notebook/textbook lines where **CTC and PARSeq-2D agree 100%**. |

---

## System Architecture

```mermaid
flowchart TD
    IMG["Full Image (Notebook / Textbook / Street Photo)"] --> DET["Stage 1: Oriented Text Detector (YOLOv11-OBB / DBNet++)"]
    DET --> CROP["Dewarped Line Crops"]
    CROP --> ROUTER["Stage 2: Tiny Script Router (~1ms MobileNetV3-Small)"]

    ROUTER -- "Meetei Mayek (mni_Mtei)" --> TPS["TPS Rectifier (Un-warp skew/curve)"]
    ROUTER -- "Bengali Script (mni_Beng)" --> AS_OCR["Pretrained Assamese/Bengali OCR (IndicPhotoOCR / EasyOCR as)"]
    ROUTER -- "English / Mixed" --> EN_OCR["Pretrained English OCR (PaddleOCR / EasyOCR en)"]

    subgraph MF["MayekFormer-2D (~20M Params, BF16)"]
        TPS --> STEM["IBN Multi-Scale Conv Stem (H=48 -> H'=3, W'=W/4)"]
        STEM --> GRL["Train-Only: GRL Domain/Writer Adversarial Head"]
        STEM --> ENC["Anisotropic 2D-RoPE Hybrid Encoder (6 Blocks on 3xW' Grid)"]
        ENC --> TRIBAND["TriBand Cross-Gating (Top / Core / Bottom Fusion)"]
        TRIBAND --> CTC["Head A: Fast Orthographic CTC + 3-Slot Factor Aux Heads"]
        ENC -- "Full 2D (3xW') Keys/Values" --> PARSEQ["Head B: 2D-RoPE PARSeq Iterative Refinement Decoder"]
        CTC -- "Draft Sequence" --> PARSEQ
    end

    CTC -- "Live Camera Mode (<8ms)" --> DEC["Orthotactic Grammar Filter + KenLM Beam Search"]
    PARSEQ -- "Photo / Handwriting Ultra Mode" --> DEC
    DEC --> OUT["Canonical Meetei Mayek Unicode + Bounding Polygons"]
```

---

## The Complete 56-Character Meetei Mayek Collection Guide (For 30+ Handwritten Fonts)

Each writer fills out **one single printable A4 sheet** (generated automatically by `scripts/generate_font_sheet.py` with 4 ArUco corner markers for auto-cropping) containing all **56 standard Unicode Meetei Mayek characters (`U+ABC0–U+ABFF`)**:

### 1. Mapi Mayek — 27 Base Letters (`U+ABC0–U+ABDA`)
*18 indigenous letters + 9 borrowed consonant letters (Lom Iyek):*

| # | Code | Glyph | Name | # | Code | Glyph | Name | # | Code | Glyph | Name |
| :- | :--- | :---: | :--- | :- | :--- | :---: | :--- | :- | :--- | :---: | :--- |
| 1 | `U+ABC0` | ꯀ | Kok | 10 | `U+ABC9` | ꯉ | Ngou | 19 | `U+ABD2` | ꯒ | Gok *(Lom)* |
| 2 | `U+ABC1` | ꯁ | Sam | 11 | `U+ABCA` | ꯊ | Thou | 20 | `U+ABD3` | ꯓ | Jham *(Lom)* |
| 3 | `U+ABC2` | ꯂ | Lai | 12 | `U+ABCB` | ꯋ | Wai | 21 | `U+ABD4` | ꯔ | Rai *(Lom)* |
| 4 | `U+ABC3` | ꯃ | Mit | 13 | `U+ABCC` | ꯌ | Yang | 22 | `U+ABD5` | ꯕ | Ba *(Lom)* |
| 5 | `U+ABC4` | ꯄ | Pa | 14 | `U+ABCD` | ꯍ | Huk | 23 | `U+ABD6` | ꯖ | Jil *(Lom)* |
| 6 | `U+ABC5` | ꯅ | Na | 15 | `U+ABCE` | ꯎ | Un | 24 | `U+ABD7` | ꯗ | Dil *(Lom)* |
| 7 | `U+ABC6` | ꯆ | Chil | 16 | `U+ABCF` | ꯏ | I | 25 | `U+ABD8` | ꯘ | Ghou *(Lom)* |
| 8 | `U+ABC7` | ꯇ | Til | 17 | `U+ABD0` | ꯐ | Pham | 26 | `U+ABD9` | ꯙ | Dhou *(Lom)* |
| 9 | `U+ABC8` | ꯈ | Khou | 18 | `U+ABD1` | ꯑ | Atiya | 27 | `U+ABDA` | ꯚ | Bham *(Lom)* |

### 2. Lonsum Mayek — 8 Final / Coda Consonants (`U+ABDB–U+ABE2`)
| # | Code | Glyph | Name | # | Code | Glyph | Name |
| :- | :--- | :---: | :--- | :- | :--- | :---: | :--- |
| 28 | `U+ABDB` | ꯛ | Kok Lonsum | 32 | `U+ABDF` | ꯟ | Na Lonsum |
| 29 | `U+ABDC` | ꯜ | Lai Lonsum | 33 | `U+ABE0` | ꯠ | Til Lonsum |
| 30 | `U+ABDD` | ꯝ | Mit Lonsum | 34 | `U+ABE1` | ꯡ | Ngou Lonsum |
| 31 | `U+ABDE` | ꯞ | Pa Lonsum | 35 | `U+ABE2` | ꯢ | I Lonsum |

### 3. Cheitap Mayek — 8 Dependent Vowel Signs (`U+ABE3–U+ABEA`)
*On the printable A4 sheet, each Cheitap cell includes a faint light-blue dotted square representing the base letter position so writers draw the mark at its exact natural size and relative position (above/below/right/etc.):*

| # | Code | Glyph (on ꯀ) | Name | Typical Visual Zone |
| :- | :--- | :---: | :--- | :--- |
| 36 | `U+ABE3` | ꯀꯣ (`ꯣ`) | Onap | Side / Post-base |
| 37 | `U+ABE4` | ꯀꯤ (`ꯤ`) | Inap | Side / Post-base |
| 38 | `U+ABE5` | ꯀꯥ (`ꯥ`) | Anap | Side / Post-base |
| 39 | `U+ABE6` | ꯀꯦ (`ꯦ`) | Yenap | Above / Top-right |
| 40 | `U+ABE7` | ꯀꯧ (`ꯧ`) | Sounap | Side / Top-right |
| 41 | `U+ABE8` | ꯀꯨ (`ꯨ`) | Unap | Below-base |
| 42 | `U+ABE9` | ꯀꯩ (`ꯩ`) | Cheinap | Above / Top-right |
| 43 | `U+ABEA` | ꯀꯪ (`ꯪ`) | Nung (Anusvara) | Above-base |

### 4. Khudam Mayek — 3 Punctuation & Structural Marks (`U+ABEB–U+ABED`)
| # | Code | Glyph | Name | Role |
| :- | :--- | :---: | :--- | :--- |
| 44 | `U+ABEB` | ꯫ | Cheikhei | Sentence full stop (double danda) |
| 45 | `U+ABEC` | ꯀ꯬ (`꯬`) | Lum Iyek | Heavy tone mark (above/side) |
| 46 | `U+ABED` | ꯀ꯭ (`꯭`) | Apun Iyek | Conjunct underline / killer (below-base, links two consonants) |

### 5. Cheishing Mayek — 10 Digits (`U+ABF0–U+ABF9`)
| # | 47 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 56 |
| :- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Code** | `U+ABF0` | `U+ABF1` | `U+ABF2` | `U+ABF3` | `U+ABF4` | `U+ABF5` | `U+ABF6` | `U+ABF7` | `U+ABF8` | `U+ABF9` |
| **Glyph** | ꯰ | ꯱ | ꯲ | ꯳ | ꯴ | ꯵ | ꯶ | ꯷ | ꯸ | ꯹ |
| **Value** | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |

> [!TIP]
> **Zero Manual FontForge Work:** Our `sheet_to_font.py` pipeline runs on Colab Pro — you just photograph the 30+ filled A4 sheets on your phone, upload the photos to Google Drive (`/MyDrive/MayekLens/raw_font_sheets/`), and the script automatically rectifies the 4 ArUco markers, extracts all 56 glyphs per writer (removing the light-blue guide box via HSV color thresholding!), and outputs **both** a clean per-writer raster glyph bank (for direct stitching) **and** a compiled `.ttf` font (via `potrace` + `fonttools`)!

---

## User Review Required

> [!IMPORTANT]
> **Architecture Safeguard:** `MayekFormer-2D` is a novel script-native architecture (`3-Band 2D-RoPE` + `TriBand Cross-Gating` + `3-Slot Orthographic Aux` + `PARSeq-2D Refinement` + `GRL`). To ensure zero risk over the 7-month timeline, `scripts/benchmark_baselines.py` will train and compare **Vanilla CRNN-CTC** and **SVTR-Tiny** on the exact same splits — giving you publishable ablation tables and a guaranteed safety net.

> [!NOTE]
> **Zero Open Questions Remaining:** All prior questions (7-month B.Tech timeline, 30+ DIY handwritten fonts with 56-char specification, 100% Colab Pro + Google Drive storage) are now resolved. Once you approve this plan (or instruct another agent to execute it), implementation can begin immediately with Component 1.

---

## Proposed Changes

All code files below live in `c:\Users\Renn\Documents\Projects\AI\` (lightweight code/configs/tests only, `<5 MB` local disk usage). Heavy artifacts live solely under `/content/drive/MyDrive/MayekLens/` on Colab Pro.

### Component 0: Week-1 HoD Institutional Approval Deliverables (Priority #1 — Days 1–7)

#### [NEW] [hod_poc_app.py](file:///c:/Users/Renn/Documents/Projects/AI/demo/hod_poc_app.py)
- Clean, avant-garde **Gradio web app** launched directly from Colab Pro (public share URL the HoD can test on their own phone/laptop in 30 seconds).
- **Tab 1 — Live Photo Lens PoC:** Upload/snap a printed Meetei Mayek textbook/signboard photo → detects text lines → runs **Week-1 `MayekFormer-2D` v0.1** (trained in ~2 hrs on Colab Pro L4 on 25K synthetic printed/photo lines) → displays extracted Unicode + off-the-shelf `IndicTrans2` English/Hindi/Bengali-script translation **overlaid in-place on the image**.
- **Tab 2 — Failure-Mode Proof:** Side-by-side comparison showing our v0.1 output vs. Tesseract/EasyOCR failure on the exact same Meetei Mayek photo.
- **Tab 3 — Live 56-Char Sheet Extractor:** Upload a phone photo of a filled A4 handwriting grid → watch ArUco rectification + 56-glyph contact sheet extraction live.

#### [NEW] [hod_proposal_brief.md](file:///c:/Users/Renn/Documents/Projects/AI/docs/hod_proposal_brief.md)
- Crisp 2-page institutional R&D pitch tailored specifically to the **NIELIT Imphal HoD / Executive Director** (citing the 2021–2031 Manipur Official Language Act, ICML 2026 & WMT 2026 gaps, `IndicPhotoOCR`'s exclusion of Meitei, and the strategic positioning of NIELIT Imphal alongside IIIT Manipur's ISHAAN & NIT Manipur's TTS), including concrete institutional asks (official handwriting collection drive across campus, GPU/lab support, IndiaAI / MeitY / BHASHINI alignment).

---

### Component 1: Canonical Meetei Mayek Unicode Grammar & Configs

#### [NEW] [vocab_mtei.yaml](file:///c:/Users/Renn/Documents/Projects/AI/configs/vocab_mtei.yaml)
- Canonical 56-char Meetei Mayek core alphabet (`U+ABC0–U+ABFF`) + space, common punctuation, optional historical extensions (`U+AAE0–U+AAFF`), and special tokens (`<blank>`, `<bos>`, `<eos>`, `<pad>`).
- Explicit **3-Slot Orthographic Factorization tables** (`base_slot`, `cheitap_slot`, `modifier_slot`).

#### [NEW] [synth_engine.yaml](file:///c:/Users/Renn/Documents/Projects/AI/configs/synth_engine.yaml) & [mayekformer_2d.yaml](file:///c:/Users/Renn/Documents/Projects/AI/configs/mayekformer_2d.yaml)
- Drive paths (`/content/drive/MyDrive/MayekLens/...`), MSR width buckets (`[128, 256, 384, 512, 768]`), augmentation probabilities, loss weights, and Colab Pro L4 BF16 training hyperparameters.

#### [NEW] [unicode_grammar.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/unicode_grammar.py)
- Canonical Unicode NFC normalizer and sanitizer for Meetei Mayek.
- Lossless **grapheme-cluster parser** (`text -> List[GraphemeSlot]`) producing `(base_id, cheitap_id, mod_id)` targets for the 3-Slot auxiliary loss while keeping the exact raw Unicode token stream for primary CTC & PARSeq-2D losses.
- **Orthotactic Constraint Masker** for decoding (blocks standalone *Cheitap* after space, duplicate *Apun* `U+ABED U+ABED`, *Cheitap* on digits/*Lonsum*, etc.).

---

### Component 2: Automated 56-Char Font Sheet & 3-Layer Colab Data Engine

#### [NEW] [generate_font_sheet.py](file:///c:/Users/Renn/Documents/Projects/AI/scripts/generate_font_sheet.py)
- Generates a crisp, printable **A4 PDF/PNG 56-character collection sheet** with 4 ArUco corner markers, clear printed reference glyphs + names in each header, and a faint light-blue base guide box in *Cheitap*/*Lum*/*Apun* cells (easily stripped via HSV color mask during extraction).

#### [NEW] [sheet_to_font.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/data/sheet_to_font.py)
- Runs on Colab Pro over phone photos of the 30+ filled A4 sheets in Google Drive:
  - Detects 4 ArUco markers → homography perspective rectification → slices all 56 boxes → strips blue guidelines → binarizes & trims ink cleanly.
  - Saves both a **per-writer glyph bank** (`writer_XX/{U+XXXX}.png`) AND compiles a **standard Unicode `.ttf` font** (`potrace` vectorization + `fonttools` with `GPOS` combining-mark anchor rules) for each writer!

#### [NEW] [corpus_builder.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/data/corpus_builder.py)
- Runs on Colab Pro; downloads ungated **`wikimedia/wikipedia` (`20231101.mni`)** + **`MWirelabs/meitei-monolingual-corpus`** (converted via `aksharamukha` `Bengali -> MeeteiMayek`) + **`PMC9679442`** printed transcripts directly to Drive/Colab NVMe.
- Extracts 1–12 word lines, oversamples rare *Cheitap*/*Apun*/*Lonsum*/*Cheishing* tokens, and builds a **5-gram KenLM** binary for decoding.

#### [NEW] [synth_printed.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/data/synth_printed.py)
- HarfBuzz-shaped (`Pillow+raqm` / `PangoCairo`) renderer across `Noto Sans Meetei Mayek`, `Eeyek Unicode`, `Eyek Pro`, `Eyek Ahobi`, and `RATHA` (with automatic legacy-to-Unicode label mapping).
- Generates **WebDataset `.tar` shards** directly on Colab NVMe → synced to Drive, with 2 realistic profiles (`Augraphy` + `Albumentations`):
  1. **Textbook/Document Photo Profile** (book-spine shading, curve warp, camera tilt, uneven lighting, paper grain, blur, JPEG).
  2. **Wild Scene/Signboard Profile** (metal/banner textures, colored text/backgrounds, specular glare, fading, extreme skew).

#### [NEW] [synth_handwriting.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/data/synth_handwriting.py)
- **Sub-Engine A (30+ Writer Multi-Font + Elastic TPS Engine):** Renders real Manipuri lines using your **30+ custom handwritten `.ttf` fonts**, plus **TPS elastic distortion**, per-character rotation/scale/baseline jitter, ink pressure/color variation (blue ballpoint, black gel, pencil), and synthetic ruled/grid/blank notebook paper backgrounds — multiplying 30+ real writers into **300+ distinct synthetic handwriting styles**!
- **Sub-Engine B (Real-Glyph Stitcher):** Stitches isolated glyphs from your 30+ writer glyph banks + Mendeley `3337bdvx3v.3` (and TUMMHCD if obtained) using script-accurate 2D anchor placement (including realistic top-right drift on above-base *Cheitap* signs).

#### [NEW] [dataset.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/data/dataset.py)
- Streams WebDataset `.tar` shards efficiently from Colab NVMe/Drive.
- **Multi-Size Aspect-Preserving (MSR) Bucketed Sampler:** `H = 48`, dynamic widths `[128, 256, 384, 512, 768]`.
- Tracks `domain_id` & `writer_id` for GRL adversarial training and enforces **strict writer-disjoint splits**.

---

### Component 3: Custom Architecture — **MayekFormer-2D**

#### [NEW] [tps_rectifier.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/models/tps_rectifier.py)
- Lightweight localization network (~0.8M params) predicting `K=16` fiducial control points (8 top, 8 bottom) to un-warp perspective tilt, curved textbook spines, and slanted notebook baselines.

#### [NEW] [backbone_2d.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/models/backbone_2d.py)
- **IBN Multi-Scale Conv Stem:** 4-stage residual stem using **Instance-Batch Normalization (IBN)** (`50% IN / 50% BN` in stages 1–2) to strip lighting/ink/paper style bias. Downsamples `H: 48 -> 24 -> 12 -> 6 -> 3` and `W: W -> W/4`, outputting a **3-Band Vertical Grid `[B, 384, 3, W//4]`**.
- **Anisotropic 2D-RoPE Hybrid Transformer (6 Blocks):** Multi-scale 3×3 depthwise local stroke mixer + Multi-Head Self-Attention with **Anisotropic 2D-RoPE** (`y in {0,1,2}`, `x in [0..W//4-1]`) + SwiGLU FFN.

```python
# Tensor flow preserving 2D orthographic geometry end-to-end:
# x      : [B, 3, 48, W]       (aspect-preserving MSR width W in {128..768})
# z      : [B, 384, 3, W//4]   (Band 0=Top marks, Band 1=Core Mapi/Lonsum, Band 2=Bottom marks)
# h_2d   : [B, 3, W//4, 384]   (2D-RoPE encoded grid fed directly to PARSeq-2D cross-attention)
# h_seq  : [B, W//4, 384]      (TriBand Cross-Gated sequence fed to Orthographic CTC)
```

#### [NEW] [triband_fusion.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/models/triband_fusion.py)
- Learned **Tri-Band Spatial Cross-Gating** module with explicit band embeddings and local `±2`-column cross-band gating (`Core <-> Top` and `Core <-> Bottom`) so slanted above/below *Cheitap*/*Apun* marks bind cleanly to their parent consonant.

#### [NEW] [heads.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/models/heads.py)
- **Head A (Orthographic CTC + 3-Slot Factor Aux):** Main Unicode CTC head + 3 training-only auxiliary CTC heads (`Base`, `Cheitap`, `Modifier`) wired to their respective vertical bands.
- **Head B (2D-RoPE PARSeq Iterative Refinement Decoder, 2 Layers):** Permutation Language Modeling (`6` permutations/batch) cross-attending directly over the uncollapsed `3 × W//4` 2D grid with 2D-RoPE; refines Head A's CTC draft in 1–2 parallel passes at inference.
- **Training-Only GRL Adversarial Head:** Gradient Reversal Layer (`lambda: 0 -> 0.2`) + MLP predicting writer/domain ID, forcing writer-invariant latent features with zero inference cost.

#### [NEW] [mayekformer.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/models/mayekformer.py)
- Unified `MayekFormer2D` (~20M total params; ~15.5M in `fast_ctc` mode), BF16-safe, `torch.compile` and ONNX-export ready.

---

### Component 4: 3-Stage Colab Pro Training & Semi-Supervised Pipeline

#### [NEW] [losses.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/training/losses.py)
- `L_total = 1.0 * L_parseq_perm + 0.6 * L_ctc_main + 0.25 * (L_slot_base + L_slot_cheitap + L_slot_mod) + lambda_grl * L_domain_adv`
- Includes label smoothing (`0.05`) and diacritic-weighted CTC loss scaling.

#### [NEW] [train.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/training/train.py)
- **Stage 1 — Synthetic Pretraining (~8–12 hrs on Colab Pro L4, ~7–10 GB VRAM BF16):** 250K–300K balanced synthetic lines (printed + photo/signboard + 30+-writer synthetic handwriting) with progressive degradation curriculum.
- **Stage 2 — Real-World Fine-Tuning (~1–2 hrs on L4):** 70% real labeled anchor data (`PMC9679442` + photographed BOSEM textbooks + Imphal signboards + ~1,200–1,500 labeled lines from ~30–40 real notebooks) + 30% synthetic replay.
- **Stage 3 — Dual-Head Agreement EMA Semi-Supervised Self-Training (~1–2 hrs on L4):** Runs EMA teacher over **3,000–8,000 unlabeled real lines** from remaining notebooks & textbooks; retains only lines where **`CTC == PARSeq-2D`**, mean confidence `>= 0.92`, and orthotactic grammar passes, then fine-tunes student.

#### [NEW] [decode.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/training/decode.py)
- `fast_ctc` (live camera `<8 ms/line`) and `ultra_refine` (CTC draft → 2-pass PARSeq-2D refinement → orthotactic grammar filter + KenLM beam reranking).

---

### Component 5: Full-Image Dual-Script Pipeline & Colab Runner

#### [NEW] [detector.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/pipeline/detector.py)
- Oriented text-line detector (`YOLOv11-OBB` fine-tuned on ~400–600 annotated notebook/textbook/signboard photos) with perspective deskewing and reading-order sorting.

#### [NEW] [script_router.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/pipeline/script_router.py)
- `<1 ms` `MobileNetV3-Small` classifying crops into `mni_Mtei`, `mni_Beng`, or `en`.

#### [NEW] [full_image_ocr.py](file:///c:/Users/Renn/Documents/Projects/AI/src/mayek_ocr/pipeline/full_image_ocr.py)
- End-to-end API routing `mni_Mtei` → **`MayekFormer-2D`**, `mni_Beng` → pretrained Assamese/Bengali OCR (`IndicPhotoOCR`/`EasyOCR as`, covering Manipuri `ৰ`/`ৱ`), `en` → pretrained English OCR.

#### [NEW] [colab_pro_train.ipynb](file:///c:/Users/Renn/Documents/Projects/AI/notebooks/colab_pro_train.ipynb)
- Turnkey Colab Pro L4/A100 notebook syncing code from GitHub/Drive, generating fonts & WebDataset shards directly on Colab NVMe → Google Drive, running Stages 1–3 with auto-resume checkpoints, and logging evaluation tables.

#### [NEW] [evaluate.py](file:///c:/Users/Renn/Documents/Projects/AI/scripts/evaluate.py) & [benchmark_baselines.py](file:///c:/Users/Renn/Documents/Projects/AI/scripts/benchmark_baselines.py)
- Reports **CER**, **Character Accuracy (`1 - CER`)**, **WER**, **`1 - NED`**, **Diacritic-Only Error Rate (*Cheitap/Apun*)**, and **latency (ms/line)** across 4 held-out test buckets (Printed Scans, Textbook Photos, Wild Imphal Signboards, Unseen-Writer Notebooks) vs. **Vanilla CRNN-CTC**, **SVTR-Tiny**, and **Tesseract `mni`**.

---

## Verification Plan

### Automated Tests (Lightweight, Local or Colab CPU)
```powershell
pytest tests/ -v
```
- `tests/test_unicode_grammar.py`: Verifies canonical NFC normalization, lossless 3-slot grapheme factorization, and orthotactic constraint masking on real Meetei Mayek samples.
- `tests/test_mayekformer_shapes.py`: Verifies forward/backward pass, dynamic MSR widths (`128, 256, 384, 512, 768`), BF16 stability, GRL gradient reversal sign flip, `fast_ctc` vs. `ultra_refine` outputs, and parameter budget (`<=25M`).
- `tests/test_sheet_and_synth.py`: Tests ArUco sheet generation/extraction round-trip on a synthetic filled sheet, plus HarfBuzz rendering & ground-truth integrity checks (using tiny in-memory fixtures so local disk usage stays near zero).

### Manual & Empirical Verification (Colab Pro)
1. **Sheet & Font QA:** Visually inspect extracted 56-glyph contact sheets from the first 3 photographed handwritten A4 sheets before batch-processing all 30+ writers.
2. **Synthetic Rendering QA:** Visually inspect a 50-line contact sheet (printed, signboard, and 30+-writer synthetic handwriting) to confirm **zero broken *Cheitap*/*Apun* shaping** before Stage 1 training.
3. **Milestone Accuracy Gates:**
   - **Gate 1 (Post Stage 1 Synthetic):** `>=92%` Char Accuracy on textbook photos; `>=75%` zero-shot Char Accuracy on unseen real notebooks.
   - **Gate 2 (Post Stage 2 Real Fine-Tune + Stage 3 EMA):** **`>=95%` Char Accuracy on printed/photographed textbooks**, **`>=90%` on wild signboards**, and **`>=90%` on unseen legible handwriting** (beating CRNN/SVTR baselines cleanly on *Cheitap/Apun* error rate).
   - **Gate 3 (Full-Image Visual Audit):** Run `full_image_ocr.py` on 20 unseen phone photos (notebooks, BOSEM pages, mixed-script Imphal signboards) and inspect bounding boxes + extracted Unicode text manually.
