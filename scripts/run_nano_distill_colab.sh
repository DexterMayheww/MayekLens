#!/usr/bin/env bash
# Self-contained, resumable Colab runner for MayekFormer-Nano-Rep Distillation & Empirical Benchmark.
# Usage:
#   bash scripts/run_nano_distill_colab.sh [dataset|train|export|all] [nano_rep_192|nano_rep_256]
set -euo pipefail

STAGE="${1:-all}"
PRESET="${2:-nano_rep_192}"
REPO_DIR="${REPO_DIR:-/content/MayekLens}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/MayekLens}"
WORK_ROOT="${WORK_ROOT:-/content/work}"
FONTS_DIR="${WORK_ROOT}/fonts"
CORPUS_DIR="${WORK_ROOT}/corpus_nano"
SYNTH_DIR="${WORK_ROOT}/synth_nano"
REPORTS_DIR="${DRIVE_ROOT}/reports/nano_${PRESET}"
TEACHER_CKPT="${DRIVE_ROOT}/checkpoints/phase22_v22/best.pt"
if [[ -f "${DRIVE_ROOT}/checkpoints/phase221_v221/best.pt" ]]; then
  TEACHER_CKPT="${DRIVE_ROOT}/checkpoints/phase221_v221/best.pt"
fi
BASELINE_ONNX="${DRIVE_ROOT}/releases/mobile_onnx_v22/mayekformer_ctc_int8.onnx"
CKPT_OUT="${DRIVE_ROOT}/checkpoints/${PRESET}"
ONNX_OUT="${WORK_ROOT}/mobile_onnx_${PRESET}"

mkdir -p "${WORK_ROOT}" "${FONTS_DIR}" "${REPORTS_DIR}" "${CKPT_OUT}" "${ONNX_OUT}"
cd "${REPO_DIR}"

run_dataset() {
  if [[ -f "${SYNTH_DIR}/train/manifest.jsonl" && -f "${SYNTH_DIR}/val/manifest.jsonl" ]]; then
    echo "=== [Stage: dataset] Reusing existing ${SYNTH_DIR} ==="
    return 0
  fi
  echo "=== [Stage: dataset] Building multi-font corpus & synthetic renders ==="
  python -u -m mayek_ocr.data.corpus_builder \
    --out-dir "${CORPUS_DIR}" \
    --target-train 40000 \
    --target-val 2500 \
    --rare-drill-ratio 0.18 \
    --apun-unap-ratio 0.10 \
    --til-drill-ratio 0.10

  python -u -m mayek_ocr.data.synth_printed \
    --train-lines "${CORPUS_DIR}/train_lines.txt" \
    --val-lines "${CORPUS_DIR}/val_lines.txt" \
    --out-dir "${SYNTH_DIR}" \
    --fonts-dir "${FONTS_DIR}"
}

run_train() {
  echo "=== [Stage: train] Distilling Teacher (${TEACHER_CKPT}) -> ${PRESET} ==="
  local RESUME_ARGS=()
  if [[ -f "${CKPT_OUT}/last.pt" ]]; then
    echo "Resuming from ${CKPT_OUT}/last.pt"
    RESUME_ARGS+=(--resume "${CKPT_OUT}/last.pt")
  fi
  python -u -m mayek_ocr.training.distill_nano \
    --config configs/mayekformer_nano.yaml \
    --preset "${PRESET}" \
    --train-manifest "${SYNTH_DIR}/train/manifest.jsonl" \
    --val-manifest "${SYNTH_DIR}/val/manifest.jsonl" \
    --teacher-ckpt "${TEACHER_CKPT}" \
    --out-dir "${CKPT_OUT}" \
    "${RESUME_ARGS[@]}"
}

run_export() {
  echo "=== [Stage: export] Rep-Fuse + Static QDQ INT8 + Empirical Benchmark vs v2.2 ==="
  local BASE_ARGS=()
  if [[ -f "${BASELINE_ONNX}" ]]; then
    BASE_ARGS+=(--baseline-onnx "${BASELINE_ONNX}")
  fi
  python -u scripts/export_nano_onnx.py \
    --checkpoint "${CKPT_OUT}/best.pt" \
    --config configs/mayekformer_nano.yaml \
    --preset "${PRESET}" \
    --out-dir "${ONNX_OUT}" \
    --val-manifest "${SYNTH_DIR}/val/manifest.jsonl" \
    --calib-samples 200 \
    --bench-samples 250 \
    --threads 4 \
    "${BASE_ARGS[@]}"

  cp -f "${ONNX_OUT}/nano_benchmark_report.json" "${REPORTS_DIR}/nano_benchmark_report.json" || true
  cp -f "${CKPT_OUT}/history.json" "${REPORTS_DIR}/history.json" || true
}

case "${STAGE}" in
  dataset) run_dataset ;;
  train)   run_train ;;
  export)  run_export ;;
  all)
    run_dataset
    run_train
    run_export
    ;;
  *)
    echo "Unknown stage: ${STAGE}. Expected: dataset|train|export|all"
    exit 1
    ;;
esac
echo "=== Nano-Rep (${PRESET}) stage '${STAGE}' complete ==="
