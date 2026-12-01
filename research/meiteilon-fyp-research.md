# Final-Year Project Research Report: Meiteilon AI/ML at NIELIT Imphal

**Prepared:** November 30, 2026  
**Target Institution:** NIELIT Imphal (Constituent Campus, NIELIT Deemed-to-be-University)  
**Compute Envelope:** Google Colab Pro (T4 15 GB / L4 22.5 GB / A100 40 GB) + Frontier AI coding/data-engineering support  
**Candidate Projects Evaluated:**
- **Option A:** Google Lens-style Meiteilon visual translator (Scene/Document OCR via custom CRNN/CNN/SVTR or VLM + post-trained IndicTrans2 / Qwen3.5-4B)
- **Option B:** Conversational bidirectional Meiteilon speech-to-speech / TTS translator (ASR + MT + TTS)

---

## Executive Verdict

**Option A (Google Lens-style Meiteilon Visual Translator)** is decisively stronger on **feasibility**, **uniqueness**, and **academic acceptance / impressiveness at NIELIT Imphal**.

| Criterion | Option A: Meiteilon Lens (OCR + MT) | Option B: Conversational Bidirectional S2S / TTS |
| :--- | :--- | :--- |
| **Ecosystem Gap / Uniqueness** | **Very High.** Zero mainstream open-source OCR engines (IndicPhotoOCR, EasyOCR, PaddleOCR, Surya, Google Cloud Vision) natively support Meetei Mayek (`mni_Mtei`) scene text. | **Low–Medium.** AI4Bharat already ships `IndicConformer` (`mni`), `IndicTrans2`, and `Indic-Parler-TTS` (`Ranjit`/`Laishram`), NIT Manipur published Meetei Mayek TTS (Aug 2025), and BHASHINI already partnered with Manipur Govt IT Dept. |
| **Colab Pro Feasibility** | **High.** Custom CRNN/SVTR trains in **4–8 GB VRAM** (T4/L4); `IndicTrans2-1B` LoRA uses **8–16 GB VRAM**; `Qwen3.5-4B` BF16 LoRA uses **~10 GB VRAM** on L4 (22.5 GB). Unlimited synthetic training images can be generated programmatically. | **Tight / Brittle.** Only ~20–24 hrs of gated Manipuri audio exist; audio/waveform fine-tuning burns Colab Pro CUs rapidly; running bidirectional ASR+MT+TTS simultaneously needs 10–16 GB VRAM with multi-second autoregressive TTS latency. |
| **NIELIT Imphal Fit** | **Exact Match.** Aligns with NIELIT Imphal's Computer Vision, Image Processing (ED Dr. Yumnam Jayanta Singh's research area), AR/VR (STPI OctaNE Imphal CoE), and IndiaAI Lab focus—while filling a gap where NIELIT Imphal has no flagship Meiteilon project yet. | **Moderate.** Risk of examiner skepticism ("cascaded BHASHINI/AI4Bharat wrapper") unless substantial custom speech modeling is demonstrated on scarce audio data. |
| **Real-World Impact (2026–2031)** | Directly addresses the **Manipur Official Language (Amendment) Act, 2021** transition window (through March 2031), bridging Meetei Mayek signage/textbooks, legacy Bengali-script archives, and English/Hindi speakers. | Useful, but script-mismatch traps (pretrained Manipuri ASR/TTS use **Bengali script**, not Meetei Mayek) and latency hurt live demo reliability. |

---

## 1. NIELIT Imphal & Manipur AI/ML Landscape

### 1.1 NIELIT Imphal Profile, Labs & Faculty Alignment
- **Governance & Academic Programs:** NIELIT Imphal (`https://www.nielit.in/imphal`), under MeitY, Govt. of India, is a constituent campus of **NIELIT Deemed-to-be-University** (`https://nielit.ac.in`, notified via `pib.gov.in`). It offers **B.Tech CSE (AI & ML)**, **M.Tech (AI)**, **Ph.D.**, as well as **BCA, MCA, M.Sc. (IT), B.Sc. (CS), DCSE, DECE, and PGDCA** (`admissions.nic.in`, `nielit.in`, `nielit.ac.in`). At NIELIT Deemed-to-be-University's inaugural national convocation, NIELIT Imphal M.Tech (AI) students swept top national awards (`pib.gov.in`).
- **Leadership & R&D Research Focus:**
  - Executive Director **Dr. Yumnam Jayanta Singh** lists **Artificial Intelligence, Data Analytics, Expert Systems, and Image Processing** as core research specializations (`nielit.in`).
  - NIELIT Imphal operates dedicated **AI, IoT, and VLSI R&D laboratories**, an **Artificial Intelligence Mission Laboratory (AIML)** at Akampat (`e-pao.net`), and **IndiaAI Lab** skilling tracks in Data Curation, Annotation, and Analytics (`nielit.in`).
- **Active Funded Projects & CoEs at NIELIT Imphal:**
  - **STPI OctaNE Centre of Excellence (Imphal):** NIELIT Imphal is an academic/technical partner in MeitY/STPI's North-East OctaNE network, where the Imphal CoE specifically focuses on **AR/VR** (`indiatimes.com`).
  - **UAS / Drone Capacity Building (MeitY):** Joint project with NIELIT J&K covering drone electronics and aerial CV/analytics (`meity.gov.in`, `nielit.in`).
  - **EEG Depth of Anesthesia Monitoring (MeitY):** Biomedical signal R&D with MTU, PGIMER Chandigarh, JNIMS, and Shija Hospitals (`nielit.in`).
  - **Semiconductor & Defense Capacity Building:** *ChipCraft* (with MTU) and IAF PCB repair training (`pib.gov.in`).
- **Strategic Institutional Gap:** Unlike IIIT Manipur (ISHAAN MT grant), Manipur University (printed Meetei Mayek OCR benchmark), and NIT Manipur (Meitei Mayek TTS), **NIELIT Imphal does not currently anchor a flagship public Meiteilon / Meetei Mayek AI project**. A well-engineered, benchmarked Meiteilon Lens project gives NIELIT Imphal a strong showcase aligned with its Image Processing, AR/VR, and IndiaAI strengths.

### 1.2 Existing Meiteilon AI/ML Work Across Manipur Institutions

#### A. Meetei Mayek OCR (Printed, Handwritten, Scene Text, VLMs)
- **Manipur University (Printed Characters):** Yanglem Loijing Khomba Khuman et al., *"A benchmark dataset for printed Meitei/Meetei script character recognition"*, *Data in Brief* — `https://pmc.ncbi.nlm.nih.gov/articles/PMC9679442/` | Mendeley DOI: `https://doi.org/10.17632/rw4b2zdk95`. Contains 824 scanned pages and **51,460 isolated characters** (27 consonants, 7 half-consonants, 8 vowels, 10 numerals).
- **Handwritten Character Recognition (IIIT Manipur / BHU / Community):**
  - Pangambam Sendash Singh (BHU), 5,000+ handwritten character dataset across 5 categories (*Mapi, Lonsum, Cheitap, Cheising, Khutam*) — Mendeley DOI: `https://doi.org/10.17632/3337bdvx3v`.
  - Dr. Kishorjit Nongmeikapam (IIIT Manipur) et al.: HOG+SVM (96.92%, *Sādhanā*), Gradient+kNN (94.29%, ICON), CNN (*ACM TALLIP*) — all on **isolated characters**.
  - Community open-source (Chingkheinganba Rajkumar): ConvNeXt/EfficientNetV2/ResNet on 55-class TUMMHCD (`https://github.com/chingkheinganba231005/Handwritten-Meitei-Mayek-Recognition`, `https://huggingface.co/Chingkheinganba/handwritten-meitei-mayek-recognition`).
- **Natural Scene Text:** Early/small-scale work by Chingakham Neeta Devi et al. — MSER+SWT detection (IEEE CGVIS 2015), CNN character recognition (Springer CCIS 2023), and YOLOv7 multilingual scene detection — **none released a large public end-to-end scene-text line/word recognition + translation benchmark**.
- **2026 VLM Frontier:** Agniva Maiti, Aditya Tiwari, Dwarikanath Mahapatra, Sudipta Roy, Yash Sinha, Dhruv Kumar, Murari Mandal (June 2026), *"Bridging the Visual Gap: Resource-Efficient VLM Adaptation for Meitei Mayek using Synthetic Multi-Modal Mixtures"*, **ICML 2026 GlobalSouthML Workshop** (`openreview.net`, `icml.cc`). Explicitly documents **"zero-shot script blindness"** of SOTA VLMs on Meitei Mayek and demonstrates that synthetic rendered OCR + QLoRA (PaliGemma-3B) produces large ANLS/VQA gains.
- **Exact Prior-Art Exceptions Beyond Single-Character CNNs (Viva Accuracy Check):**
  - **Heuristic full-page printed pipelines & legacy Tesseract:** Traditional binarization + Horizontal Projection Histogram line/word/character slicing → CNN/VGG/SVM, plus community `indic-ocr/tessdata` (`mni.traineddata`). Restricted to clean, flat printed scans; break on wild camera photos/signboards and have no translation pipeline.
  - **Cropped handwritten single-word recognition:** `chingkheinganba231005/meitei-mayek-word-recognition` (segmentation-free handwritten single-word recognizer on pre-cropped words; no full-image text detection, no wild scene support, no translation).
  - **Commercial / Roadmap Tools:** **Sarvam Vision** (closed commercial API for document OCR); **`meiteimayek.com`** explicitly lists photo/document OCR as an **upcoming roadmap item** (not yet shipped).
  - **What remains genuinely first (open/public in Manipur):** An **end-to-end full-image wild scene + document visual translator** combining text detection + segmentation-free sequence OCR (`CRNN/SVTR` & `Qwen3.5-4B`) + OCR-robust dual-script translation + Lens-style in-place overlay + an open Imphal signboard benchmark.

#### B. Meiteilon Machine Translation (MT)
- **ISHAAN Project (IIIT Manipur):** MeitY TDIL Sanction `11(14)/2018-HCC(TDIL)` (**₹2.44 Cr**), PI Dr. Nongmeikapam Kishorjit Singh, Chief-PI Prof. Pushpak Bhattacharyya (IIT Bombay). Built English↔Manipuri & Hindi↔Manipuri NMT and the **Ishaan Android app** under BHASHINI (`iiitmanipur.ac.in`, `imphaltimes.com`).
- **AI4Bharat IndicTrans2 (TMLR 2023):** `https://arxiv.org/abs/2305.16307` | `https://github.com/AI4Bharat/IndicTrans2`. MIT-licensed; explicitly supports both `mni_Mtei` and `mni_Beng`.
- **WMT 2026 Dual-Script Benchmark:** Kshetrimayum Boynao Singh, Asif Ekbal, Partha Pakray (Oct 2026), *"Script Matters: Benchmarking Open-Source Machine Translation for Manipuri in Meetei-Mayek and Bengali Script"*, **WMT 2026** (`https://aclanthology.org/2026.wmt-main.200/`). Exposes that FLORES-200 historically only had `mni_Beng`, and proves **IndicTrans2 scores ~36.75–37.01 chrF++ on `eng→mni_Beng` vs. only ~32.89–33.16 chrF++ on `eng→mni_Mtei`** (~4 chrF++ deficit), while general LLMs struggle severely with native Meetei Mayek.
- **Earlier NE NLP Milestones:** Moirangthem et al. (ICON 2023, `2023.icon-1.19`), Salam Michael Singh & Loitongbam Sanayai Meetei et al. (MMTLRL 2021 `2021.mmtlrl-1.2`; ICON 2021 `2021.icon-main.8`, `2021.icon-main.9`).

#### C. Meiteilon Speech (ASR & TTS)
- **NIT Manipur (Aug 2025):** Gangular Singh Irengbam et al., *"Text to Speech System for Meitei Mayek Script"*, `https://arxiv.org/abs/2508.06870` — Tacotron 2 + HiFi-GAN + custom Meitei Mayek→ARPAbet tonal phoneme mapping.
- **IIIT Manipur (2025):** Thangjam Clarinda Devi, Kabita Thaoroijam, Kishorjit Nongmeikapam — dialect-aware SSL Manipuri ASR (*JISEM*, 2025) using ULCA (~10 hrs) + LDCIL corpora.
- **BHASHINI State Integration:** DIBD signed MoUs with the Government of Manipur's Dept. of IT (BHASHINI Rajyam Workshop, Imphal) to integrate Manipuri voice/MT services into state e-governance (`bhashini.gov.in`, `meity.gov.in`).

### 1.3 Legal & Societal Context: Dual-Script Reality (2021–2031)
Under **The Manipur Official Language (Amendment) Act, 2021** (*Manipur Act No. 7 of 2021*, Manipur Extraordinary Gazette No. 427, March 10, 2021; `manipurgovtpress.nic.in`), "Manipuri Language" was redefined as *Meeteilon written in Meetei Mayek*, with a **10-year concurrent transition window for Bengali script lasting until March 2031**. BOSEM/COHSEM textbooks, road signs, and government offices use Meetei Mayek, while older generations, archives, and legacy publications remain in Bengali script (`thehindu.com`). This creates real daily demand for camera-based **Meetei Mayek ↔ English / Hindi / Bengali-Script** visual translation.

---

## 2. Technical Audit: Models, Datasets & Gaps (Late 2026)

### 2.1 Meetei Mayek OCR Engines Audit (`U+ABC0–U+ABFF`, Ext `U+AAE0–U+AAFF`)

| Tool / Service | Primary Source | Native `mni_Mtei` Scene OCR? | Exact Status |
| :--- | :--- | :--- | :--- |
| **Google Cloud Vision API / Lens** | `cloud.google.com/vision/docs/languages` | **No** | Google Translate supports `mni-Mtei` text (since May 2022), but Cloud Vision OCR does **not** list `mni`/`mni-Mtei`; live Lens OCR on wild Meetei Mayek is unreliable. |
| **IndicPhotoOCR (Bhashini / IITJ)** | `https://github.com/Bhashini-IITJ/IndicPhotoOCR` | **No** | Covers English + 11 Indian languages; **Meitei is explicitly excluded / marked "in the pipeline"** in BSTD/IndicPhotoOCR. |
| **EasyOCR** | `https://github.com/JaidedAI/EasyOCR` | **No (`mni_Beng` only)** | Maps `mni` to Bengali script weights only. |
| **PaddleOCR (DBNet / SVTR / PARSeq)** | `https://github.com/PaddlePaddle/PaddleOCR` | **No (but trainable)** | No pretrained `mni_Mtei` weights, but natively supports custom character dictionaries (`dict.txt`) for fast SVTR/PARSeq training. |
| **Surya OCR** | `https://github.com/VikParuchuri/surya` | **No** | Covers major Indic scripts; no Meetei Mayek. |
| **Tesseract OCR** | `https://github.com/indic-ocr/tessdata` | **Printed only (legacy)** | Not in official Tesseract packs; community `mni.traineddata` is printed-document only, weak on wild camera photos. |
| **Sarvam Vision** | `sarvam.ai` | **Closed/API (22 langs)** | Proprietary document-intelligence VLM; not an open-weights student training base. |

### 2.2 Post-Training Candidates: IndicTrans2 vs. Qwen3.5-4B

#### IndicTrans2 (`AI4Bharat`, MIT License)
- **Checkpoints:** `ai4bharat/indictrans2-indic-en-dist-200M` / `1B` and `en-indic` counterparts.
- **Training Data Reality (`ai4bharat/BPCC`):** Manipuri has **~386.9K `mni_Beng` pairs** vs. only **~42.8K `mni_Mtei` pairs** (0 pairs in Samanantar) — directly causing the ~4 chrF++ `mni_Mtei` quality deficit.
- **Data Multiplier Hack:** Using the open-source **`aksharamukha`** library for lossless `Bengali → MeeteiMayek` transliteration converts BPCC's 386.9K `mni_Beng` pairs into `mni_Mtei` training data (9× data expansion!)—plus injecting synthetic OCR character-confusion noise creates an **OCR-robust Meiteilon translator**.
- **Colab Pro VRAM:** `1B` LoRA fine-tuning takes **8–16 GB VRAM** (runs on T4 or L4); `dist-200M` full fine-tuning takes **4–8 GB VRAM** and runs at <2 GB inference.

#### Qwen3.5-4B (`Qwen/Qwen3.5-4B`, Apache 2.0)
- **Confirmed Specs:** `https://huggingface.co/Qwen/Qwen3.5-4B` (Base: `Qwen/Qwen3.5-4B-Base`). **Natively multimodal** early-fusion VLM (~4B params) with hybrid **Gated DeltaNet (linear attention) + Gated Attention** (3:1 ratio, 32 layers, 262K context, 248,320 vocab).
- **Language Support:** Explicitly lists **Meitei (Manipuri)** among its expanded **201 languages and dialects**. However, like other VLMs (Maiti et al., ICML 2026), zero-shot visual OCR on Meetei Mayek needs task-specific fine-tuning.
- **Critical Colab Pro Training Gotcha (Unsloth):**
  - **BF16 LoRA requires ~10 GB VRAM** → fits cleanly on **Colab Pro L4 (22.5 GB)** or **A100 (40 GB)**.
  - **Avoid 4-bit QLoRA on Qwen3.5:** Unsloth documents elevated quantization divergence on Qwen3.5's hybrid Gated DeltaNet layers. Use **BF16 LoRA on L4** (or fall back to `Qwen/Qwen3-VL-4B-Instruct` if forced onto 4-bit T4).
  - Requires recent `transformers` (`>=4.57` / v5) for Gated DeltaNet kernels.

### 2.3 Meiteilon Speech Corpora & Pretrained Models Audit (Option B)

#### Open Manipuri Speech Datasets
- **IndicVoices (ASR, `arXiv:2403.01926`):** **20 hrs** total (15h train / 88 speakers, 1h val, 4h test) — gated HF, Bengali script transcripts.
- **IndicVoices-R (TTS, `arXiv:2409.05356`):** **23.99 hrs** (9,312 utterances, 127 speakers) — gated HF, Bengali script.
- **IITM IndicTTS (`IndicTTS_Manipuri`):** **~20.75 hrs** studio read speech (1 male 10.61h, 1 female 10.14h).
- **Shrutilipi / Kathbath / OpenSLR / Common Voice:** **0 hrs / excluded** for Manipuri.

#### Pretrained Speech Models
- **Supported (`mni`):**
  - `ai4bharat/indicconformer_stt_mni_hybrid_ctc_rnnt_large` (120M) & `indic-conformer-600m-multilingual` (NeMo CTC-RNNT) — **outputs Bengali script**, not Meetei Mayek.
  - `facebook/mms-1b-all` — religious-domain wav2vec2 adapter, Bengali/legacy script.
  - `ai4bharat/indic-parler-tts` — 2 official Manipuri voices (**Ranjit**, **Laishram**), ~4.2 GB FP32 VRAM, **expects Bengali script** (degrades on Meetei Mayek), **high autoregressive DAC decoding latency**.
- **NOT Supported (`mni` absent):** OpenAI **Whisper** (`large-v3`), **IndicWhisper** (Vistaar — 12 langs), **Meta SeamlessM4T v2**, **IndicF5** (11 langs — excludes `mni`), **Meta MMS-TTS** (no `mni` checkpoint), **XTTS-v2 / Chatterbox / Orpheus**.

---

## 3. Colab Pro Compute Envelope

| GPU Tier | Usable VRAM | System RAM | Burn Rate | Hours per 100 CU | Best Role in Project |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T4** | 15 GB | ~12.7 GB | ~1.15–1.44 CU/hr | ~70–85 hrs | Synthetic data gen, CRNN/SVTR training, `IndicTrans2` inference/200M FT |
| **L4** | **22.5 GB** | ~53 GB | ~1.71–2.40 CU/hr | ~40–50 hrs | **Primary workhorse:** BF16 LoRA on `Qwen3.5-4B`, `IndicTrans2-1B` LoRA, DBNet/SVTR |
| **A100** | 40 GB | ~83.5 GB | ~5.37–8.47 CU/hr | ~12–18 hrs | Fast final ablations / large-batch runs |

---

## 4. Recommended Winning Architecture: "MeiteiLens" (Option A+)

To maximize **custom ML depth**, **uniqueness**, **Colab Pro efficiency**, and **live-demo wow factor** at NIELIT Imphal, build a **Dual-Script Meiteilon Visual Translator** with a head-to-head research ablation:

1. **Data Engine (Powered by Frontier AI + Local Collection):**
   - **Synthetic Meetei Mayek Scene & Document Generator (50K–150K line/word crops):** Render Manipuri text (`BPCC` + `ManipuriGPT-Corpus-v1.1` + `Aksharamukha`-converted text) using **Noto Sans Meetei Mayek** + **Eeyek Unicode** via HarfBuzz (`Pillow`+`raqm`/`uharfbuzz`) onto perspective-warped, shadowed, blurred street/signboard backgrounds.
   - **Real Imphal Field Test Set (300–500 photos):** Photograph actual Imphal shopfronts, road signs, government boards, BOSEM textbooks, and newspapers on your phone + hand-label ground truth. *(Instant academic gold — nobody has published an open Imphal scene-text OCR+MT test set!)*
2. **Core Architecture — Two Systems Compared (Publishable Ablation!):**
   - **System 1 (Modular, Fast, Custom — Production App Engine):**
     - **Detector:** Script-agnostic **DBNet (PaddleOCR)** or **YOLOv8/v11** fine-tuned for Meetei Mayek/Bengali/English text regions.
     - **Custom Recognizer:** **CRNN / SVTR-Tiny / PARSeq** (~10–30M params) trained from scratch/finetuned on synthetic + Manipur Univ printed dataset (`PMC9679442`) + real crops (**4–8 GB VRAM**). Falls back to EasyOCR/PaddleOCR for Bengali-script detections.
     - **Post-Trained Translator:** **`IndicTrans2-indic-en-dist-200M`** (or `1B` LoRA) post-trained on `BPCC` `mni_Mtei` + `Aksharamukha`-transliterated `mni_Beng` (386.9K pairs) + **synthetic OCR-noise augmentation** to fix both the WMT 2026 ~4 chrF++ script gap and real-world OCR typos.
   - **System 2 (End-to-End Frontier VLM — Research Benchmark):**
     - **`Qwen/Qwen3.5-4B`** post-trained with **BF16 LoRA on Colab Pro L4 (~10 GB VRAM)** on synthetic + real image→(Meetei Mayek transcription + English translation) pairs, directly extending Maiti et al. (ICML 2026) from document VQA to **in-the-wild scene translation**.
3. **Demo UX & Killer Add-Ons:**
   - **Live Camera / Upload AR Overlay** (Mobile PWA / Flutter / React + FastAPI backend): Replaces detected Meetei Mayek text on signboards with overlaid English/Hindi/Bengali-script text in-place (true Google Lens UX — resonates with NIELIT Imphal's STPI OctaNE AR/VR culture).
   - **Dual-Script Mode:** Translates `Meetei Mayek → English / Hindi / Bengali-Script Manipuri` (and `Bengali-Script → Meetei Mayek / English`).
   - **Optional "Speak Translation" Button:** One-click audio playback using `Indic-Parler-TTS` (via `Aksharamukha` bridge) or Web Speech API for English — gives voice accessibility **without** taking on Option B's latency/ASR brittleness.

### Suggested Evaluation Metrics (Examiner-Proof)
- **OCR:** Character Error Rate (CER), Word Error Rate (WER), Normalized Edit Distance (`1 - NED`) on printed vs. real Imphal scene photos.
- **Translation:** `chrF++` and `BLEU` on `IN22-Gen` / WMT 2026 `mni_Mtei` test split + end-to-end Image-to-Translation `chrF++` on real Imphal signboards.
- **Systems:** End-to-end latency (ms/image) and VRAM footprint comparing **Modular (`DBNet + SVTR/CRNN + IndicTrans2`)** vs. **VLM (`Qwen3.5-4B` LoRA)** vs. **Zero-shot baselines (`Qwen3.5-4B` zero-shot, `Tesseract mni`, `Google Lens` qualitative failure cases)**.

---

## 5. Deep-Dive: Public Meetei Mayek OCR Datasets, Fonts & Synthetic Generation Strategy

### 5.1 Complete Inventory of Available Datasets

| Dataset | Type | Size | Access / Source | Best Role |
| :--- | :--- | :--- | :--- | :--- |
| **Manipur Univ Printed (`PMC9679442`)** | Printed full pages + XML + isolated chars | **824 pages** + **51,460 chars** (52 classes) | PubMed Central (`PMC9679442`) / Mendeley (`10.17632/rw4b2zdk95`) | Real printed line/page & char training + eval |
| **TUMMHCD** (Hijam & Saharia, 2022) | Isolated handwritten chars | **85,124 chars** (55 classes; ~72.3K train / ~12.8K test) | Academic (Tezpur Univ, *The Visual Computer* 2022) | Source glyphs for synthetic handwritten word/line stitching |
| **Mendeley Handwritten (`3337bdvx3v.3`)** | Isolated handwritten chars | **5,000+ chars** (5 categories, 31.7 MB ZIP) | Direct download: `https://dx.doi.org/10.17632/3337bdvx3v.3` | Immediate glyph pool for synthetic handwriting stitching |
| **Mayek27 + MM Dataset** (NIT Manipur) | Handwritten chars + full pages | **4,900 chars** + **189 full pages** | Academic paper (Inunganbi et al.) | Extra handwritten page reference (if obtainable via author) |
| **`DayanandaThokchom/english-TO-meitei-mayek`** | Clean Unicode Meitei Mayek text | **460,000+ rows** | Hugging Face (`DayanandaThokchom/english-TO-meitei-mayek`) | Massive vocabulary/sentence source for synthetic rendering + LM |
| **`BPCC` + `ManipuriGPT-Corpus-v1.1`** | Multi-domain Manipuri text | 42.8K `mni_Mtei` (+ 386.9K via `Aksharamukha`) | Hugging Face (`ai4bharat/BPCC`, `nanskong/ManipuriGPT-Corpus-v1.1`) | Diverse sentence corpus for synthetic OCR rendering & KenLM |

### 5.2 Meetei Mayek Fonts for Synthetic Generation
- **Unicode Fonts:** `Noto Sans Meetei Mayek` (Google Fonts), `Eeyek Unicode` (`Eeyek.ttf`), `Eyek Pro`, `Eyek Ahobi`.
- **Legacy Print / Newspaper Fonts:** `RATHA` / *Hueiyen Lanpao* font series (note: legacy non-Unicode ASCII-encoded fonts can still be used to render authentic newspaper glyph shapes as long as ground-truth labels are stored in standard Unicode).
- **Custom Handwritten TTF Fonts (High ROI):** Creating 5–10 custom handwritten Meetei Mayek `.ttf` fonts from friends/classmates via **Calligraphr / FontForge** (~15 min per writer) unlocks instant multi-writer HarfBuzz-shaped rendering with exact Unicode labels.

### 5.3 Recommended 3-Layer Synthetic + Real Data Pipeline (OCR-Only Phase)
1. **Layer 1 — Printed & Camera-Photo Synthetic Engine (100K+ lines):** Render real Manipuri lines across all available Meetei Mayek fonts via HarfBuzz (`Pillow`+`raqm`/`Pango`) + realistic camera/document degradations (`Augraphy` + `Albumentations`: perspective warp, page curvature, shadows, glare, motion blur, ink bleed, signboard backgrounds).
2. **Layer 2 — Hybrid Synthetic Handwriting Engine (100K+ lines):**
   - *Glyph-Stitching Composer:* Stitch real isolated glyphs (`TUMMHCD` 85K + Mendeley `3337bdvx3v.3` 5K) into real Manipuri words/lines with baseline wave, slant, stroke-width jitter, ruled-notebook backgrounds, and proper vertical placement of *Cheitap*/*Apun* diacritics.
   - *Elastic-Deformed Handwriting Fonts:* Render custom handwritten `.ttf` fonts + apply Thin-Plate Spline (TPS) / elastic distortion, per-character scale/tilt jitter, and pen-ink variations.
   - *(Avoid training a diffusion/GAN handwriting generator from scratch — high compute cost and prone to mangling Meetei Mayek diacritics.)*
3. **Layer 3 — Real Fine-Tuning & Unseen-Writer Evaluation:**
   - **50–100 real notebooks** (just 2–3 pages each × ~15 lines = **1,500–4,500 real handwritten lines** across 50–100 unique writers) is an exceptionally strong real dataset for low-resource HTR.
   - **Strict Split Rule:** Hold out 15–20 completely unseen notebook writers exclusively for testing (zero writer leakage) alongside photographed BOSEM textbooks & real Imphal signboards.

### 5.4 Feasibility Assessment of Accuracy Targets
- **Printed (`>95%`):** **Realistic** — `>=96%` Character Accuracy (`CER <= 4%`) and `>=92–95%` Word Accuracy on textbook photos are very achievable.
- **All Handwritings (`>=90%`):**
  - **`>=90%` Character Accuracy (`CER <= 10%`)** on legible-to-moderate unseen handwritings: **Ambitious but achievable** using Layer 1+2 synthetic pretraining + fine-tuning on 50–100 real notebooks + character/word LM decoding.
  - **`>=90%` Word Accuracy (`WER <= 10%`)** or `>=90%` on *all* messy/cursive handwritings: **Too ambitious** for a solo FYP (even `meitei-mayek-word-recognition` hits `12–20% WER` on clean cropped words). Define the formal target clearly as **Character Accuracy (`1 - CER`)** with secondary WER reporting.
