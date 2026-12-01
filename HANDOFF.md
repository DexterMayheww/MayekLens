# Session Handoff — **MayekLens / MayekFormer-2D v2** (Week 1 HoD Sprint)

**Last Updated:** 2026-12-02  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Latest Verified Code Commit:** `fb64740` (plus this `HANDOFF.md`)

---

## 1. Project Context & Locked Constraints

- **Goal:** Build Manipur's strongest open, end-to-end **Meetei Mayek (`U+ABC0–U+ABFF`) OCR & Visual Translator** for a **solo** NIELIT Imphal 7th–8th Sem B.Tech Final-Year Project pitched as an institutional R&D showcase (`Dec 2026 – June 2027`). See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) and [research/meiteilon-fyp-research.md](research/meiteilon-fyp-research.md).
- **Local Disk Constraint (CRITICAL):** Local `C:` drive has minimal free space (`~16 GB`). Keep `c:\Users\Renn\Documents\Projects\AI` strictly lightweight (`<5 MB` code/configs/tests/tiny assets; currently `~496 KB`). **NEVER** download datasets, install heavy CUDA PyTorch, or store checkpoints locally.
- **Cloud Compute & Storage:**
  - **Google AI Pro** on account **`authuser=3`** (access to CPU, T4, L4, G4, A100).
  - Persistent storage: `/content/drive/MyDrive/MayekLens/`
  - Ephemeral fast NVMe scratch: `/content/work/` (wiped when switching runtimes or starting a new session).
  - **Recommended Notebook Workflow:** Keep a working copy via **`File → Save a copy in Drive`** (in `/MyDrive/MayekLens/`) so cell outputs auto-save without Git conflicts; Cell 0 runs `git pull` from `DexterMayheww/MayekLens` to grab `.py` updates instantly.

---

## 2. What Is Already Built, Verified & Pushed

All **Week 1 (HoD Institutional Approval Sprint)** code is implemented, locally syntax/unit-verified (`495.5 KB`), and pushed to `origin/main`:

| Component | Key Files | Status |
| :--- | :--- | :--- |
| **Canonical Grammar** | `configs/vocab_mtei.yaml`, `src/mayek_ocr/unicode_grammar.py`, `tests/test_unicode_grammar.py` | **PASSED** (56 native chars, lossless 3-slot factorization incl. `C1+꯭+C2` & `Cheitap+Nung`, orthotactic validator/repairer) |
| **56-Char ArUco Sheet** | `src/mayek_ocr/data/sheet_layout.py`, `scripts/generate_font_sheet.py`, `src/mayek_ocr/data/sheet_to_font.py`, `assets/MayekLens_56Char_Handwriting_Sheet_A4.pdf` | **PASSED on Colab** (`93.2 KB` printable A4 PDF visually QA'd; coral-red + B&W-safe guides preserve black/blue pen; ArUco tilt-warp round-trip passed in Colab `pytest`) |
| **MayekFormer-2D v2** | `src/mayek_ocr/models/{tps_rectifier,backbone_2d,triband_fusion,heads,mayekformer}.py`, `tests/test_mayekformer_shapes.py` | **Implemented & Fixed (`76458c1`)** — `H=64 -> H'=4` IBN stem, 6× `MayekAxialMixer` (`3×3`+`3×1`+`1×5` DWConvs + 2D-RoPE SDPA + SwiGLU), Soft-Band Vertical Attention Router, TriBand Cross-Gating, Band-Gated CTC + 3-Slot Aux, `OrthoRefine-2D` (1D/2D-RoPE refiner), exact residual Zero-Init TPS, training-only GRL |
| **OCR Data Engine** | `src/mayek_ocr/data/{corpus_builder,synth_printed,dataset}.py`, `configs/synth_engine.yaml` | **Fixed (`97bbdb4`)** — Uses institutional native `mni_Mtei` corpora (`wikimedia/wikipedia` `20231101.mni` + `HuggingFaceFW/fineweb-2` `mni_Mtei` + rare drills) strictly for OCR rendering; **script-run Latin fallback added** to eliminate `▯` tofu boxes on ASCII digits/punctuation + tilt-before-gradient seam fix |
| **Trainer & Metrics** | `src/mayek_ocr/training/{losses,decode,train}.py`, `configs/mayekformer_2d.yaml` | **PASSED (`week1_poc` trained 12/12 epochs on T4 FP16)** — Fixed `aa891dd` (`SM>=8.0` check so T4 uses native `FP16 + GradScaler` instead of emulated BF16). Final val: **Ultra Char Acc `99.99%`** (`CER 0.013%`, `WER 0.077%`, `1-NED 99.994%`, `Diacritic ER 0.007%`), **CTC Char Acc `99.98%`**. Verified `best.pt` (`250.29 MB`) saved & loadable on Drive |
| **HoD Demo & Pitch** | `demo/overlay_renderer.py`, `demo/hod_poc_app.py`, `docs/hod_proposal_brief.md`, `notebooks/week1_hod_poc.ipynb` | **Ready to launch (Cell 4)** — 3-tab minimalist Gradio app (Telea-inpainted Lens AR overlay with `IndicTrans2` + ungated `Aksharamukha`/`NLLB-200` fallback, EasyOCR/Tesseract failure proof, live 56-char extractor) + solo NIELIT Imphal pitch brief |

### Recent Bugfixes & Verified Runs Already Pushed
1. **`76458c1` + `97bbdb4`:** Verified **20/20 `pytest` PASSED** on Colab (`4.45s`) and **25,999 train / 2,000 val** synthetic lines rendered (`raqm=True`) with **zero `▯` tofu boxes** (visually confirmed on `qa_contact_sheet_week1.png`).
2. **`aa891dd`:** `train.py` now checks `torch.cuda.get_device_capability(device)[0] >= 8` for native `BF16`, ensuring Tesla T4 (`SM 7.5`) uses native `FP16 + GradScaler` instead of slow emulated BF16.
3. **`fb64740`:** `notebooks/week1_hod_poc.ipynb` Cell 0 guards `drive.mount('/content/drive')` with `if not os.path.ismount('/content/drive'):` to avoid redundant Drive OAuth prompts on already-mounted runtimes.

### Persisted Google Drive Artifacts (`/content/drive/MyDrive/MayekLens/`)
- `checkpoints/week1_poc/best.pt` (`250.29 MB` — verified `torch.load` clean, Epoch 12, `99.99%` Ultra Char Acc)
- `checkpoints/week1_poc/last.pt` (`250.29 MB`)
- `checkpoints/week1_poc/history.json` (`0.01 MB`)
- `synth_week1.tar` (`256.89 MB` — archived 26K train + 2K val rendered dataset for instant NVMe restore)
- `qa_contact_sheet_week1.png` (`0.71 MB` — visually verified zero tofu boxes / clean diacritics)

---

## 3. Antigravity Integrations State

- **Google Drive Plugin (`antigravity-plugins-official/plugin/gdrive`):** Installed in Antigravity.
- **Colab MCP (`colab-mcp`):** **Working reliably with two caveats:**
  1. `open_colab_browser_connection` opens Brave on `authuser=0` with a **60-second timeout** (`session.py`). Paste the `#mcpProxyToken=...&mcpProxyPort=...` into the `authuser=3` tab (*Command Palette → Connect to a local Colab MCP server*) **within 60 seconds** (and don't click Connect on account 0). If the 60s timeout expires, `colab-mcp` cancels `_start_task` and must be restarted in Antigravity's MCP Servers panel before retrying.
  2. `colab-mcp` has a `1 MB` WebSocket frame limit — never call `get_cells(includeOutputs=True)` on cells displaying `>1 MB` inline PNGs (like Cell 2's full PNG).

---

## 4. Exact Next Steps (Resume Here in the New Session)

1. **Open `week1_hod_poc.ipynb` on Colab (`authuser=3`) with `T4 GPU`** (lowest CU burn, `<4 GB VRAM`).
   - *(Tip: save a copy via **File → Save a copy in Drive** in `/MyDrive/MayekLens/` so Colab caches Drive OAuth and outputs cleanly.)*
2. **Run Cell 0** (mounts Drive, syncs `MayekLens`, installs dependencies). *(No need to re-run Cells 1–3 unless retraining — `best.pt` is already saved on Drive!)*
3. **Run Cell 4 (`hod_poc_app.py --share`):**
   - Loads `/content/drive/MyDrive/MayekLens/checkpoints/week1_poc/best.pt` (`99.99%` val Char Acc).
   - Optional: add `HF_TOKEN` in Colab Secrets (`🔑`) if using gated `ai4bharat/indictrans2-indic-en-dist-200M` (otherwise automatic ungated `Aksharamukha` + `facebook/nllb-200-distilled-600M` fallback runs).
   - Test **Tab 1 & Tab 2** on **3–5 real phone photos from Imphal** (BOSEM textbook page, newspaper clipping, road/office signboard).
   - Print 1–2 copies of [assets/MayekLens_56Char_Handwriting_Sheet_A4.pdf](assets/MayekLens_56Char_Handwriting_Sheet_A4.pdf), fill with black/blue pen, snap a phone photo, and verify **Tab 3** live extraction before the HoD pitch using [docs/hod_proposal_brief.md](docs/hod_proposal_brief.md).
