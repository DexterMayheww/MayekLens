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

## 3. Live Week-1 Proof-of-Concept Ready for Immediate Demonstration

Before requesting institutional backing, we have already built and verified **3 tangible deliverables**:
1. **Live Web Lens Demo (`MayekLens PoC`):** Upload any printed Meetei Mayek textbook/signboard photo on a phone/laptop → live script-agnostic line detection → `MayekFormer-2D v2` OCR → in-place AR translation overlay (`English` / `Hindi` / `Bengali Script`).
2. **Side-by-Side Failure Audit:** Live proof comparing `MayekFormer-2D v2` against `EasyOCR` and `Tesseract` on the same Imphal photos.
3. **Live 56-Char ArUco Sheet Extractor:** Print our single-page A4 sheet (color or B&W), write with a normal black/blue pen, snap a phone photo, and watch all 56 glyphs rectify and extract automatically.

---

## 4. 7-Month Roadmap & Target Benchmarks (`Dec 2026 – June 2027`)

| Phase | Timeline | Key Milestones & Quantitative Targets |
| :--- | :--- | :--- |
| **Phase 0 (Done)** | Dec 2026 (Wk 1) | `MayekFormer-2D v2` architecture, 56-char ArUco sheet pipeline, live printed Lens PoC. |
| **Phase 1A: Data Engine** | Dec 2026 – Jan 2027 | Collect **30–50+ student handwritten font sheets** via campus drive + 250K–300K synthetic lines (`wikimedia` + `FineWeb-2 mni_Mtei`). Train Stage-1 `MayekFormer-2D` vs. `CRNN` & `SVTR-Tiny` baselines. |
| **Phase 1B: Real & Semi-Sup** | Feb – Mar 2027 | Curate **NIELIT Imphal Benchmark** (30–50 real notebooks, BOSEM textbooks, 300+ Imphal signboards; strict unseen-writer split). Stage-2 fine-tune + Stage-3 Dual-Head EMA self-training + `YOLOv11-OBB` detector + script router (`mni_Mtei`/`mni_Beng`/`en`). **Targets:** `>=95%` Printed Char Acc, `>=90%` Signboard & Unseen-Handwriting Char Acc. |
| **Phase 2: Post-Trained MT & AR App** | Apr – May 2027 | Post-train `IndicTrans2` (using 9× `Aksharamukha` BPCC bridge + OCR noise) + `Qwen3.5-4B` BF16 LoRA ablation; ship real-time Google Lens AR-overlay mobile/web app. |
| **Phase 3: Publication & Viva** | June 2027 | Complete ablation tables, NIELIT Imphal thesis, and research manuscript targeting **ICDAR / ACL / ICML Workshop** & BHASHINI/MeitY open release. |

---

## 5. Institutional Support Requested from NIELIT Imphal

To scale **MayekLens** from a solo B.Tech FYP into a flagship **NIELIT Imphal R&D showcase**:
1. **Official Endorsement for Campus Handwriting Collection Drive (Zero Cost):** Permission to circulate our 1-page printable A4 sheet across NIELIT Imphal B.Tech / M.Tech / BCA / MCA batches (`~5 minutes` per student) to build Manipur's first open **50–100 writer Meetei Mayek handwriting benchmark** under NIELIT Imphal's banner.
2. **IndiaAI Lab / Compute Access (Optional Accelerator):** Access to NIELIT Imphal AI/AIML Lab workstations or IndiaAI compute credits (supplementing our personal Google AI Pro L4/T4 compute envelope) for larger multi-seed ablations and `Qwen3.5-4B` fine-tuning.
3. **STPI OctaNE AR/VR CoE & MeitY/BHASHINI Linkage:** Faculty mentorship to position the final open benchmark and AR Lens prototype for **MeitY / BHASHINI / STPI OctaNE** showcase and external publication.
