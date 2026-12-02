# Session Handoff — **MayekLens: Phase 2.1 (`v2.1.1`) Complete — Ready for Redmi Note 8 Pro Re-Test**

**Last Updated:** 2026-12-02 (Phase 2.1 Bug-Fix & Tuning Sprint Complete — `43/43` pytest passing, `100.00%` Colab parity across Dark/Light/MV scenarios, `MayekLens-OCR-v2.1.1-arm64-v8a.apk` (`56.89 MB`) built & saved to Drive!)  
**Workspace:** `c:\Users\Renn\Documents\Projects\AI` (Standalone Git repo on `main`)  
**GitHub Remote:** `https://github.com/DexterMayheww/MayekLens.git` (**Public**)  
**Target Device:** Redmi Note 8 Pro (`Helio G90T`, `arm64-v8a`, `6 GB RAM`, `~1 GB` free storage)

---

## 1. Completed in Phase 2.1 (`v2.1.1`) — All 6 Root-Caused Bugs Fixed & Verified

| # | Root Cause Fixed | Files Updated | Colab Pre-APK Verification |
|---|---|---|---|
| 1 | **Median-Edge Padding + Safe Dark-Mode Auto-Inversion + Dynamic W32:** Replaced `Color.WHITE` right-padding with exact median RGB of rightmost 4 cols (`dataset.py:89`), added grayscale/uniform dark-mode UI auto-inversion (leaving colorful MV subtitles untouched), and aligned width to multiples of 32 (`+16px` CTC margin, `<= 768`). | [MayekFormerRecognizer.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/MayekFormerRecognizer.kt) | `99.63%` CharAcc on 300 stratified val lines (~20% faster); Dark `#000000` jumped `83.10% -> 100.00%` (`DiacER 45.61% -> 0.00%`). |
| 2 | **BGR DBNet + 2×2 Dilation + Pre-Recognition Line Merging + Island Absorption + Safe Headroom:** Switched `ch_PP-OCRv3_det_infer.onnx` input to BGR, added pure-Kotlin 2×2 dilation, symmetric unclip (`0.95x / 1.05x`), horizontal line merging (`mergeBoxesIntoLines`) with 45%-overlap sub-glyph/diacritic island absorption, and midpoint-clamped Meetei headroom (`padTop=0.25h`, `padBot=0.22h`). | [DbNetDetector.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/DbNetDetector.kt) | Dark `#000000`: `11 -> 6` clean lines (`100.00%`); `rathayek` white-on-black: `9 -> 3` lines (`91.51% -> 99.06%`, `0.00%` DiacER); `RATHA99`/`Eeyek`/`Noto`: `100.00%`. |
| 3 | **Sub-Pixel Overlay Alignment + Stale Box Reset:** Shared `BitmapUtils.computeFittedCropGeometry()` between cropper and `PhotoCropScreen` overlay (including inverse rotation for `0°/90°/180°/270°`), and clear `activeResult` whenever selection corners change. | [BitmapUtils.kt](android_app/app/src/main/java/com/mayeklens/ocr/ui/BitmapUtils.kt), [PhotoCropScreen.kt](android_app/app/src/main/java/com/mayeklens/ocr/ui/PhotoCropScreen.kt), [MainActivity.kt](android_app/app/src/main/java/com/mayeklens/ocr/MainActivity.kt) | Teal boxes align strictly inside `ContentScale.Fit` image bounds (no letterbox float). |
| 4 | **5× Latency Reduction (`12.6s -> ~1.5–2.5s` target):** Probe top-2 largest merged lines at `0°` and **cache predictions** for reuse in `OcrEngine`; immediately skip `180°/90°/270°` when `aspect >= 1.25`, `conf >= 0.86`, `letterRatio >= 0.60`; skip `90°/270°` on horizontal text. | [OrientationDetector.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/OrientationDetector.kt), [OcrEngine.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/OcrEngine.kt) | Upright 6-line scan drops from **2 DBNet + 29 MayekFormer calls** -> **1 DBNet + 6 MayekFormer calls (0 wasted calls)**. |
| 5 | **Orthotactic Grammar Parity + UX Polish:** Ported `unicode_grammar.py` `is_valid_next_token` 1:1 into `MeeteiVocab.kt` (fixing *Lum* after *Lonsum*, `LUM+NUNG` canonicalization, strict *Apun* placement, and trailing *Apun* strip); added 1-tap `"View result"` / `"Last"` reopen chips and high-res `ResolutionSelector` on `CameraLensScreen`. | [MeeteiVocab.kt](android_app/app/src/main/java/com/mayeklens/ocr/ml/MeeteiVocab.kt), [CameraLensScreen.kt](android_app/app/src/main/java/com/mayeklens/ocr/ui/CameraLensScreen.kt), [build.gradle.kts](android_app/app/build.gradle.kts) | `43/43` pytest passing (including new `tests/test_mobile_pipeline.py`). |
| 6 | **Pre-APK Python Parity Mirror:** Added permanent `scripts/verify_mobile_pipeline.py` mirroring `DbNetDetector.kt` + `MayekFormerRecognizer.kt` 1:1. | [scripts/verify_mobile_pipeline.py](scripts/verify_mobile_pipeline.py), [tests/test_mobile_pipeline.py](tests/test_mobile_pipeline.py) | Verified on Colab against exact bundled Android ONNX INT8 models before Gradle build. |

---

## 2. Ready-to-Sideload Release Artifact

- **Google Drive (`authuser=3`):** `/content/drive/MyDrive/MayekLens/releases/MayekLens-OCR-v2.1.1-arm64-v8a.apk` (`56.89 MB`, `versionCode=2`, `versionName="2.1.1"`, `arm64-v8a` only, offline, zero `INTERNET` permission).
- **Bundled ML Assets:** `mayekformer_ctc_int8.onnx` (`30.31 MB`), `mayekformer_refine_int8.onnx` (`4.87 MB`), `dbnet_ppocrv4_int8.onnx` (`2.32 MB`), `vocab_mtei.json`.

---

## 3. Next Steps After Redmi Note 8 Pro Field Test of `v2.1.1`

1. Sideload `MayekLens-OCR-v2.1.1-arm64-v8a.apk` on Redmi Note 8 Pro and re-test:
   - Same dark-mode multi-line Meetei Mayek screenshot (verify accuracy, teal box alignment, and latency `< 2.5s`),
   - Live camera viewfinder on physical print / Hueiyen Lanpao newspaper,
   - MV subtitle screenshots (`rathayek` / `Eeyek`).
2. If any real-world phone crop still shows edge errors, drop 2–3 sample screenshots into `clippings/` or Drive `MayekLens/real_crops/` and run `scripts/verify_mobile_pipeline.py --clippings-dir ...` on Colab to tune before `v2.2`.

---

## 4. Locked System Constraints & Gotchas

1. **Local Windows `C:` Drive (`~16 GB` free):** Keep `c:\Users\Renn\Documents\Projects\AI\` strictly lightweight (`<5 MB`). Run all Python/ONNX benchmarks and Gradle APK builds on Colab (`/content/work/android-sdk`).
2. **Colab Pro & `colab-mcp`:** Account `authuser=3`, Drive `/content/drive/MyDrive/MayekLens/`. Always run Gradle `assembleRelease` via background `subprocess.Popen` (3-min MCP timeout).
3. **Local Untracked Files (DO NOT commit blindly):** `clippings/`, `notebooks/updated_week1_hod_poc.ipynb`.
4. **Target Phone Constraints (Redmi Note 8 Pro):** Strictly **OCR-only**, `arm64-v8a` only, keep APK `<= 65–80 MB`.
