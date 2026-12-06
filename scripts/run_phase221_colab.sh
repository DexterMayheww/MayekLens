#!/usr/bin/env bash
# Self-contained, resumable Colab runner for Phase 2.2.1 (v2.2.1: Til / Til+LaiL / Wai / Khou fix).
# Usage:
#   bash scripts/run_phase221_colab.sh [diagnose|dataset|train|verify|export|all]
set -euo pipefail

STAGE="${1:-all}"
REPO_DIR="${REPO_DIR:-/content/MayekLens}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/MayekLens}"
WORK_ROOT="${WORK_ROOT:-/content/work}"
FONTS_DIR="${WORK_ROOT}/fonts"
CORPUS_DIR="${WORK_ROOT}/corpus_v221"
SYNTH_DIR="${WORK_ROOT}/synth_phase221"
REPORTS_DIR="${DRIVE_ROOT}/reports/v221"
CKPT_V22="${DRIVE_ROOT}/checkpoints/phase22_v22/best.pt"
CKPT_OUT="${DRIVE_ROOT}/checkpoints/phase221_v221"
ONNX_OUT="${WORK_ROOT}/mobile_onnx_v221"
CLIPPINGS_DIR="${WORK_ROOT}/real_clippings"
DBNET_ONNX="${DRIVE_ROOT}/releases/mobile_onnx_v22/dbnet_ppocrv4_int8.onnx"
if [[ ! -f "${DBNET_ONNX}" ]]; then
  DBNET_ONNX="${DRIVE_ROOT}/releases/mobile_onnx/dbnet_ppocrv4_int8.onnx"
fi

mkdir -p "${WORK_ROOT}" "${FONTS_DIR}" "${REPORTS_DIR}" "${CKPT_OUT}"
cd "${REPO_DIR}"

run_diagnose_v220() {
  echo "=== [Stage: diagnose] Baseline v2.2.0 confusion probe ==="
  local EXTRA_ARGS=()
  if [[ -d "${CLIPPINGS_DIR}" && -f "${DBNET_ONNX}" ]]; then
    EXTRA_ARGS+=(--clippings-dir "${CLIPPINGS_DIR}" --dbnet-onnx "${DBNET_ONNX}")
  fi
  python -u scripts/diagnose_confusables.py \
    --checkpoint "${CKPT_V22}" \
    --config configs/mayekformer_2d.yaml \
    --preset phase1_v21 \
    --fonts-dir "${FONTS_DIR}" \
    --lines-per-family 100 \
    --out-json "${REPORTS_DIR}/confusable_v220.json" \
    "${EXTRA_ARGS[@]}"
}

run_dataset() {
  echo "=== [Stage: dataset] Build v2.2.1 corpus & synthetic renders ==="
  python -u -m mayek_ocr.data.corpus_builder \
    --out-dir "${CORPUS_DIR}" \
    --target-train 36000 \
    --target-val 2500 \
    --rare-drill-ratio 0.18 \
    --apun-unap-ratio 0.09 \
    --til-drill-ratio 0.10

  python -u -m mayek_ocr.data.synth_printed \
    --train-lines "${CORPUS_DIR}/train_lines.txt" \
    --val-lines "${CORPUS_DIR}/val_lines.txt" \
    --out-dir "${SYNTH_DIR}" \
    --fonts-dir "${FONTS_DIR}"
}

run_train() {
  echo "=== [Stage: train] Warm-start fine-tune v2.2.0 -> v2.2.1 (6 epochs, lr=1.5e-4) ==="
  local RESUME_ARGS=()
  if [[ -f "${CKPT_OUT}/last.pt" ]]; then
    echo "Resuming from existing ${CKPT_OUT}/last.pt"
    RESUME_ARGS+=(--resume "${CKPT_OUT}/last.pt")
  else
    RESUME_ARGS+=(--init-from "${CKPT_V22}")
  fi

  python -u -m mayek_ocr.training.train \
    --config configs/mayekformer_2d.yaml \
    --preset phase1_v21 \
    --train-manifest "${SYNTH_DIR}/train/manifest.jsonl" \
    --val-manifest "${SYNTH_DIR}/val/manifest.jsonl" \
    --epochs 6 \
    --lr 1.5e-4 \
    --out-dir "${CKPT_OUT}" \
    "${RESUME_ARGS[@]}"
}

run_export() {
  echo "=== [Stage: export] Export ONNX opset-17 + Dynamic INT8 & parity check ==="
  python -u scripts/export_onnx_mobile.py \
    --checkpoint "${CKPT_OUT}/best.pt" \
    --config configs/mayekformer_2d.yaml \
    --preset phase1_v21 \
    --out-dir "${ONNX_OUT}" \
    --with-refine \
    --val-manifest "${SYNTH_DIR}/val/manifest.jsonl" \
    --val-samples 250

  if [[ -f "${DBNET_ONNX}" ]]; then
    cp -f "${DBNET_ONNX}" "${ONNX_OUT}/dbnet_ppocrv4_int8.onnx"
  fi
  cp -f "${ONNX_OUT}/onnx_parity_report.json" "${REPORTS_DIR}/onnx_parity_v221.json" || true
}

run_verify() {
  echo "=== [Stage: verify] Post-training v2.2.1 confusion probe (PyTorch & ONNX INT8) ==="
  local EXTRA_ARGS=()
  if [[ -d "${CLIPPINGS_DIR}" && -f "${DBNET_ONNX}" ]]; then
    EXTRA_ARGS+=(--clippings-dir "${CLIPPINGS_DIR}" --dbnet-onnx "${DBNET_ONNX}")
  fi
  python -u scripts/diagnose_confusables.py \
    --checkpoint "${CKPT_OUT}/best.pt" \
    --config configs/mayekformer_2d.yaml \
    --preset phase1_v21 \
    --fonts-dir "${FONTS_DIR}" \
    --lines-per-family 100 \
    --out-json "${REPORTS_DIR}/confusable_v221_pt.json" \
    "${EXTRA_ARGS[@]}"

  if [[ -f "${ONNX_OUT}/mayekformer_ctc_int8.onnx" ]]; then
    python -u scripts/diagnose_confusables.py \
      --onnx-path "${ONNX_OUT}/mayekformer_ctc_int8.onnx" \
      --fonts-dir "${FONTS_DIR}" \
      --lines-per-family 100 \
      --out-json "${REPORTS_DIR}/confusable_v221_int8.json" \
      "${EXTRA_ARGS[@]}"
  fi
}

case "${STAGE}" in
  diagnose) run_diagnose_v220 ;;
  dataset)  run_dataset ;;
  train)    run_train ;;
  export)   run_export ;;
  verify)   run_verify ;;
  all)
    run_diagnose_v220
    run_dataset
    run_train
    run_export
    run_verify
    ;;
  *)
    echo "Unknown stage: ${STAGE}. Expected: diagnose|dataset|train|export|verify|all"
    exit 1
    ;;
esac
echo "=== Phase 2.2.1 stage '${STAGE}' complete ==="
