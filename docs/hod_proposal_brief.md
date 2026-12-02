# Institutional R&D Project Proposal Brief — **MayekLens**
## Script-Native 2D Meetei Mayek OCR & Real-Time Dual-Script Visual Translator

**Submitted To:** `[Head of Department Name]`, Department of `[B.Tech CSE (AI & ML) / Computer Science]`, NIELIT Imphal  
**Kind Attention:** Office of the Executive Director, NIELIT Imphal (Constituent Campus, NIELIT Deemed-to-be-University)  
**Principal Student Investigator:** `[Student Name]`, `[Roll Number]`, 7th–8th Semester (`Dec 2026 – June 2027`)  
**Proposed Faculty Mentor:** `[Faculty Mentor Name]`

---

## 1. Executive Summary & Strategic Opportunity for NIELIT Imphal

Under **The Manipur Official Language (Amendment) Act, 2021** (*Manipur Act No. 7 of 2021*), Manipuri (*Meeteilon*) written in **Meetei Mayek** (`U+ABC0–U+ABFF`) is the official script of the state, with a 10-year concurrent transition window for Bengali script lasting until **March 2031**. Today, BOSEM/COHSEM textbooks, government notices, newspapers, and Imphal road/shopfront signage are overwhelmingly in Meetei Mayek—yet **every major global and Indian OCR system fails on wild Meetei Mayek images**:

- **Google Cloud Vision / Lens:** Lists no native `mni-Mtei` OCR support; camera translation fails on Meetei Mayek signage.
- **IndicPhotoOCR (BHASHINI / IIT Jodhpur):** Supports English + 11 Indian scripts; **Meitei is explicitly excluded ("in the pipeline")**.
- **EasyOCR / PaddleOCR / Surya:** Zero pretrained Meetei Mayek scene/handwriting weights (`EasyOCR` maps `mni` solely to Bengali script).
- **Frontier VLMs (ICML 2026 GlobalSouthML Workshop):** Maiti et al. (June 2026) formally documented *"zero-shot script blindness"* of SOTA Vision-Language Models on Meetei Mayek.
- **Machine Translation Deficit (WMT 2026):** Singh et al. (Oct 2026) proved open-source `IndicTrans2` suffers a **~4 chrF++ deficit** on `mni_Mtei` vs. `mni_Beng` due to a 9× training-data imbalance in AI4Bharat's BPCC.

**Institutional Positioning Across Manipur:** While **IIIT Manipur** anchors Manipuri Machine Translation (*ISHAAN*, MeitY TDIL) and **NIT Manipur** published Meetei Mayek TTS (Aug 2025), **NIELIT Imphal does not yet anchor a flagship public Meeteilon Vision/Lens AI project**. **MayekLens** fills this exact gap—directly aligning with NIELIT Imphal's core strengths in **Image Processing & Computer Vision**, the **IndiaAI Lab** (Data Curation & Annotation), and the **STPI OctaNE Imphal AR/VR Centre of Excellence**.

---

## 2. Core Technical Innovation: **MayekFormer-2D v2** (Custom Architecture)

Rather than wrapping a generic 1D Latin OCR model (`CRNN` / `Tesseract`)—which collapses vertical height early and destroys Meetei Mayek's above/below *Cheitap* vowel signs (`U+ABE3–U+ABEA`), *Lum* tones (`U+ABEC`), and spanning *Apun Iyek* conjunct underlines (`U+ABED`)—we designed **MayekFormer-2D v2 (~22M parameters)** from first principles:

1. **IBN Multi-Scale 2D Stem (`H=64 -> H'=4, W'=W/4`):** Preserves 4 vertical feature rows end-to-end while stripping ink/paper/lighting style bias via 50/50 Instance-Batch Normalization.
2. **`MayekAxialMixer` Encoder Blocks (6 Layers):** Combines parallel **`3×3`** (loops/hooks), **`3×1`** (vertical *Cheitap* binding), and **`1×5`** (horizontal two-consonant *Apun Iyek* underline span) depthwise convolutions with **Anisotropic 2D-RoPE** attention.
3. **Soft-Band Vertical Attention Router + Tri-Band Cross-Gating:** Dynamically tracks curved/drifting handwriting baselines into 3 orthographic bands (`Top / Core / Bottom`) per column and binds slanted diacritics via `±2`-column cross-gating.
4. **Dual-Head Fast/Ultra Inference (`OrthoRefine-2D`):**
   - *Live Camera Mode (`<8 ms/line`):* Orthographic CTC + 3-Slot Factor Auxiliary supervision + formal Meetei Mayek orthotactic constraint filtering.
   - *Photo / Handwriting Ultra Mode (`~16 ms/line`):* 2-layer 1D/2D-RoPE non-autoregressive cross-attention refiner that re-reads the uncollapsed `4×W'` 2D grid on low-confidence tokens—supporting arbitrary 100+ character notebook lines with zero AR hallucination.
5. **Dual-Head Agreement Semi-Supervised Engine + 56-Char ArUco Handwriting Pipeline:** A printable A4 sheet with 4 ArUco markers + coral-red/B&W-safe guides extracts all 56 glyphs from a single phone photo in seconds, enabling a campus-wide handwriting dataset without manual cropping.

---

## 3. Working Prototypes & Verified Milestones Ready for Live Demonstration

Before requesting institutional backing, we have already engineered, trained, quantized, and field-tested **4 tangible deliverables** (all backed by `47/47` automated unit/parity tests and archived experimental logs in `docs/metrics_archive.json`):

1. **Standalone Offline Android Lens App (`MayekLens-OCR-v2.2-arm64-v8a.apk`, `56.90 MiB`, Zero Internet Required):**
   - Runs **100% offline** on a mid-range Redmi Note 8 Pro (`Helio G90T`, `6 GB RAM`) via `onnxruntime-android` Dynamic `QUInt8` (`30.31 MiB` Fast-CTC + `4.87 MiB` Ultra-Refine + `2.32 MiB` DBNet) with **100.00% exact string parity** against PyTorch FP32 (`cer_delta = 0.0`, `99.84%` val accuracy).
   - Features a pure-Kotlin `O(W·H)` integral-image **multi-column newspaper layout engine** (zero OpenCV), auto-orientation (`0°/90°/180°/270°`), safe dark-mode UI auto-inversion, and Meiteilon sentence/paragraph reconstruction.
   - **Verified on real physical clippings & multi-font validation:** **`99.73%`** multi-font validation accuracy (`0.35%` DiacER across `Noto`, `Eeyek`, `RATHA99` Hueiyen Lanpao newsprint, and `rathayek` MV subtitles), **`100.00%`** on dark/light UI & MV yellow subtitles, **`99.93%` conf** (`100%` exact) on dark-mode Noto Sans (`Apun+Unap` collision solved), **`99.52%` conf** on 1-column Hueiyen Lanpao newsprint, and **`99.30%` conf** across all **59 lines** (`2` headline banners + `3` body columns) of a 3-column Hueiyen Lanpao article.
2. **Colab-Hosted Web Lens PoC (`demo/hod_poc_app.py`):** Interactive web demo showcasing OCR + in-place AR translation overlay (`English` / `Hindi` / `Bengali Script`).
3. **Side-by-Side Failure Audit:** Live proof comparing `MayekFormer-2D v2.2` against `EasyOCR`, `Tesseract`, and Google Lens on the same Imphal newspaper clippings and signage.
4. **Live 56-Char ArUco Handwriting Sheet Extractor (`scripts/generate_font_sheet.py` + `sheet_to_font.py`):** Print our single-page A4 sheet (color or B&W), write with a normal pen, snap a phone photo, and watch all 56 glyphs rectify and extract automatically in seconds.

---

## 4. 7-Month Roadmap & Target Benchmarks (`Dec 2026 – June 2027`)

| Phase | Timeline / Status | Key Milestones & Quantitative Targets |
| :--- | :--- | :--- |
| **Phase 0–2.2 (Shipped)** | **COMPLETE (`v2.2.0`)** | `MayekFormer-2D v2.2` (`21.85M` params, `99.73%` multi-font val acc, `0.35%` DiacER), legacy `RATHA99`/Hueiyen Lanpao & MV synthetic engine, 56-char ArUco sheet pipeline, INT8 ONNX (`100%` exact parity), pure-Kotlin multi-column offline Android app (`56.90 MiB` APK). |
| **Phase 3A: Campus Handwriting Engine** | Dec 2026 – Jan 2027 | Collect **30–50+ student handwritten font sheets** via NIELIT Imphal campus drive + 250K–300K balanced printed/handwriting synthetic lines (`wikimedia` + `FineWeb-2 mni_Mtei`). Train Stage-1 `MayekFormer-2D` vs. `CRNN` & `SVTR-Tiny` baselines. |
| **Phase 3B: Real & Semi-Sup Benchmark** | Feb – Mar 2027 | Curate **NIELIT Imphal Benchmark** (30–50 real notebooks, BOSEM textbooks, 300+ Imphal signboards; strict unseen-writer split). Stage-2 fine-tune + Stage-3 Dual-Head EMA self-training + `YOLOv11-OBB` detector + script router (`mni_Mtei`/`mni_Beng`/`en`). **Targets:** `>=95%` Printed Char Acc (already exceeded at `99.73%`), `>=90%` Signboard & Unseen-Handwriting Char Acc. |
| **Phase 4: Post-Trained MT & AR Lens** | Apr – May 2027 | Post-train `IndicTrans2` (using 9× `Aksharamukha` BPCC bridge + OCR noise) + `Qwen3.5-4B` BF16 LoRA ablation; add optional cloud/companion real-time AR translation overlay to the offline OCR app. |
| **Phase 5: Publication & Viva** | June 2027 | Complete ablation tables, NIELIT Imphal B.Tech thesis, and research manuscript targeting **ICDAR / ACL / ICML Workshop** & BHASHINI/MeitY open release. |

---

## 5. Institutional Support Requested from NIELIT Imphal

To scale **MayekLens** from a solo B.Tech FYP into a flagship **NIELIT Imphal R&D showcase**:
1. **Official Endorsement for Campus Handwriting Collection Drive (Zero Cost):** Permission to circulate our 1-page printable A4 sheet across NIELIT Imphal B.Tech / M.Tech / BCA / MCA batches (`~5 minutes` per student) to build Manipur's first open **50–100 writer Meetei Mayek handwriting benchmark** under NIELIT Imphal's banner.
2. **IndiaAI Lab / Compute Access (Optional Accelerator):** Access to NIELIT Imphal AI/AIML Lab workstations or IndiaAI compute credits (supplementing our personal Google AI Pro L4/T4 compute envelope) for larger multi-seed ablations and `Qwen3.5-4B` fine-tuning.
3. **STPI OctaNE AR/VR CoE & MeitY/BHASHINI Linkage:** Faculty mentorship to position the final open benchmark and AR Lens prototype for **MeitY / BHASHINI / STPI OctaNE** showcase and external publication.
