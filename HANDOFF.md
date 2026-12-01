# Session Handoff — **MayekLens / MayekFormer-2D v2** (Week 1 HoD Sprint)

**Last Updated:** 2026-12-01  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Latest Verified Code Commit:** `97bbdb4` (plus this `HANDOFF.md`)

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
| **Trainer & Metrics** | `src/mayek_ocr/training/{losses,decode,train}.py`, `configs/mayekformer_2d.yaml` | **Ready** — Auto-detects `BF16` (L4/A100/G4) vs. `FP16 + GradScaler` (T4); logs CER, Char Acc, WER, `1-NED`, and Diacritic-Only ER; auto-saves `best.pt`/`last.pt` to Google Drive |
| **HoD Demo & Pitch** | `demo/overlay_renderer.py`, `demo/hod_poc_app.py`, `docs/hod_proposal_brief.md`, `notebooks/week1_hod_poc.ipynb` | **Ready** — 3-tab minimalist Gradio app (Telea-inpainted Lens AR overlay with `IndicTrans2` + ungated `Aksharamukha`/`NLLB-200` fallback, EasyOCR/Tesseract failure proof, live 56-char extractor) + solo NIELIT Imphal pitch brief |

### Recent Bugfixes Already Pushed (Need `git pull` on Colab Before Next Run)
1. **`76458c1` (Fixes the 2 of 20 Colab `pytest` failures):**
   - `tps_rectifier.py`: Converted TPS to pure residual displacement (`id_grid + tps(delta)`) so `delta == 0` is exact identity (`atol < 1e-6`).
   - `test_mayekformer_shapes.py`: Fixed 1-token padding typo (`"ꯃꯤꯇꯩ"` is 4 codepoints vs. `"ꯏꯝꯐꯥꯜ"` 5).
2. **`97bbdb4` (Fixes `▯` tofu boxes spotted in Cell 2 QA contact sheet):**
   - `NotoSansMeeteiMayek-*.ttf` only contains the 56 Meetei Mayek chars + space (missing 22 ASCII punct/digits). `synth_printed.py` now renders script-segmented runs aligned on a shared baseline (`NotoSansMeeteiMayek` via HarfBuzz `RAQM` + `NotoSans`/`DejaVuSans` for ASCII), moves tilt before lighting gradients, widens vertical padding (`12–20 px`), and caps blur at `0.85`.

---

## 3. Antigravity Integrations State

- **Google Drive Plugin (`antigravity-plugins-official/plugin/gdrive`):** Installed in Antigravity (user can sign in to let the agent inspect `/MyDrive/MayekLens/` logs/images directly).
- **Colab MCP (`colab-mcp`):** Configured in `C:\Users\Renn\.gemini\config\mcp_config.json` as `uvx --from git+https://github.com/googlecolab/colab-mcp colab-mcp` and pre-cached (`COLAB_MCP_READY`). Note: `open_colab_browser_connection` launches the OS default browser (Brave) at `#mcpProxyToken=...&mcpProxyPort=...` on `authuser=0` and previously timed out (`false`) — likely due to Brave `localhost` WebSocket policy or `#hash` stripping when switching to `?authuser=3`. Do not burn time on `colab-mcp` unless the user specifically asks to retry; direct Colab notebook + `git push` + Drive plugin works reliably.

---

## 4. Exact Next Steps (Resume Here in the New Session)

1. **Open the saved Drive copy of `week1_hod_poc.ipynb` on Colab (`authuser=3`) with `L4 GPU`** (or CPU → tar to Drive → L4).
2. **Run Cell 0:** Mounts Drive (ensure **"Select all"** is checked if OAuth popup appears), pulls latest `origin/main` (`76458c1` + `97bbdb4`), verifies `Pillow HarfBuzz (raqm) enabled: True` and `GPU: NVIDIA L4 | BF16 supported: True`.
3. **Run Cell 1 (`pytest tests/ -v`):** Confirm **20/20 PASSED**.
4. **Run Cell 2 (Synthetic Corpus & Rendering):** Generates 26K train + 2K val lines into `/content/work/synth_week1`. Visually inspect the **20-line QA contact sheet** to confirm **zero `▯` tofu boxes** and clean edges. Optionally archive to Drive for reuse:
   ```python
   !tar -cf /content/drive/MyDrive/MayekLens/synth_week1.tar -C /content/work synth_week1
   ```
5. **Run Cell 3 (Week-1 PoC Training on L4 `BF16`):** Trains `MayekFormer-2D v2` (`week1_poc`, 12 epochs, ~1.5–2 hrs), logging `CTC Char Acc`, `Ultra Char Acc`, and `Diacritic ER`, and saving `best.pt` / `last.pt` / `history.json` to `/content/drive/MyDrive/MayekLens/checkpoints/week1_poc/`.
   - **Target:** `>=92%` Char Accuracy on validation synthetic printed/photo/signboard lines.
6. **Switch Runtime to `T4 GPU` & Run Cell 4 (`hod_poc_app.py --share`):**
   - Optional: add `HF_TOKEN` in Colab Secrets (`🔑`) if using gated `ai4bharat/indictrans2-indic-en-dist-200M` (otherwise automatic ungated `Aksharamukha` + `facebook/nllb-200-distilled-600M` fallback runs).
   - Test **Tab 1 & Tab 2** on **3–5 real phone photos from Imphal** (BOSEM textbook page, newspaper clipping, road/office signboard).
   - Print 1–2 copies of [assets/MayekLens_56Char_Handwriting_Sheet_A4.pdf](assets/MayekLens_56Char_Handwriting_Sheet_A4.pdf), fill with black/blue pen, snap a phone photo, and verify **Tab 3** live extraction before the HoD pitch using [docs/hod_proposal_brief.md](docs/hod_proposal_brief.md).
