#!/usr/bin/env bash
# Run from the repository root after activating the documented environment.
set -euo pipefail
: "${A2_ROOT:?Set A2_ROOT to an absolute data/model/cache/results directory}"
case "$A2_ROOT" in /*) ;; *) echo 'A2_ROOT must be absolute' >&2; exit 2;; esac
PYTHON_BIN="${A2_PYTHON:-python}"
STORAGE="${A2_CACHE_STORAGE:-disk}"
EXECUTION="${A2_EXECUTION:-native}"
export PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TASKS=(scene_graph cora wikics)

run_natural() {
  local stage="$1" limit="$2" repeats="$3"
  local task entry label backend precision execution
  for task in "${TASKS[@]}"; do
    "$PYTHON_BIN" -m a2_eval cache --config "configs/a2/$task.json" --limit "$limit" --quantize
    for entry in 'gpu_g GPU-G BF16-Full native' 'gpu_r GPU-R BF16-Full native' "w8a8_suffix_full GPU-R W8A8-Suffix-Full $EXECUTION" "m4kv2 GPU-L M4KV2 $EXECUTION"; do
      read -r label backend precision execution <<< "$entry"
      "$PYTHON_BIN" -m a2_eval run --config "configs/a2/$task.json" --limit "$limit" \
        --backend "$backend" --precision "$precision" --execution "$execution" \
        --cache-storage "$STORAGE" --warmup 2 --repeats "$repeats" \
        --output-dir "$A2_ROOT/results/$stage/$task/$label-$execution"
    done
  done
}

case "${1:-help}" in
  doctor)
    "$PYTHON_BIN" -m a2_eval doctor --config configs/a2/wikics.json --require-cuda
    ;;
  models)
    "$PYTHON_BIN" -m a2_eval models --config configs/a2/scene_graph.json
    ;;
  prepare|prepare-offline)
    download_args=()
    if [[ "$1" == prepare ]]; then download_args=(--allow-download); fi
    for task in "${TASKS[@]}"; do
      "$PYTHON_BIN" -m a2_eval prepare --config "configs/a2/$task.json" "${download_args[@]}"
      "$PYTHON_BIN" -m a2_eval inspect --config "configs/a2/$task.json"
    done
    ;;
  smoke) run_natural smoke 2 1 ;;
  pilot) run_natural pilot 100 3 ;;
  formal) run_natural formal "${A2_FORMAL_LIMIT:-0}" 3 ;;
  scan|scan-formal)
    stage="$1"
    limit="${A2_SCAN_LIMIT:-2}"
    if [[ "$stage" == scan-formal ]]; then limit="${A2_SCAN_LIMIT:-100}"; fi
    "$PYTHON_BIN" -m a2_eval cache --config configs/a2/wikics.json --limit "$limit" --quantize
    for entry in 'gpu_g GPU-G BF16-Full native' 'gpu_r GPU-R BF16-Full native' "w8a8_suffix_full GPU-R W8A8-Suffix-Full $EXECUTION" "m4kv2 GPU-L M4KV2 $EXECUTION"; do
      read -r label backend precision execution <<< "$entry"
      "$PYTHON_BIN" -m a2_eval scan --config configs/a2/wikics.json --limit "$limit" \
        --lengths 8 32 128 256 512 --backend "$backend" --precision "$precision" --execution "$execution" \
        --cache-storage "$STORAGE" --warmup 2 --repeats 3 \
        --output-dir "$A2_ROOT/results/$stage/wikics/$label-$execution"
    done
    ;;
  plot)
    shopt -s nullglob
    inputs=("$A2_ROOT"/results/formal/*/*/requests.jsonl "$A2_ROOT"/results/scan-formal/*/*/requests.jsonl)
    if [[ ${#inputs[@]} -eq 0 ]]; then echo 'No formal results found' >&2; exit 2; fi
    "$PYTHON_BIN" -m a2_eval report --inputs "${inputs[@]}" --output-dir "$A2_ROOT/reports/formal" --plot
    ;;
  *) echo 'usage: bash scripts/a2_h100.sh {doctor|models|prepare|prepare-offline|smoke|pilot|scan|formal|scan-formal|plot}' ;;
esac
