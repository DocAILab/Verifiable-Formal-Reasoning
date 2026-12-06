#!/usr/bin/env bash
set -euo pipefail

# Recovered historical Llama / ProverQA evaluation; see Test/LLAMA_EXPERIMENTS.md.
# Default: 20-problem smoke. MAX_PROBLEMS=0 selects all records in INPUT_PATH.
REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${MODEL_PATH:?Set MODEL_PATH to the local Llama-3.1-8B-Instruct directory}"
: "${ADAPTER_PATH:?Set ADAPTER_PATH to the SFT or RL adapter to evaluate}"
INPUT_PATH="${INPUT_PATH:-${REPO_ROOT}/Data/ProverQA/test/all.jsonl}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a fresh directory on your data disk}"
MAX_PROBLEMS="${MAX_PROBLEMS:-20}"
NUM_SAMPLES="${NUM_SAMPLES:-3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"

if [[ "${MAX_PROBLEMS}" == "0" ]]; then SCOPE="full"; else SCOPE="smoke${MAX_PROBLEMS}"; fi
RUN_ROOT="${OUTPUT_ROOT}/${SCOPE}"
SHARD_ROOT="${RUN_ROOT}/_inputs"
LOG_ROOT="${RUN_ROOT}/_logs"
SELECTED_INPUT="${SHARD_ROOT}/selected.jsonl"
[[ ! -e "${RUN_ROOT}" ]] || { echo "Refusing to reuse existing run: ${RUN_ROOT}; choose a fresh OUTPUT_ROOT." >&2; exit 2; }

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || { echo "Missing Python: ${PYTHON_BIN}" >&2; exit 2; }
[[ -s "${MODEL_PATH}/model.safetensors.index.json" ]] || { echo "Incomplete model: ${MODEL_PATH}" >&2; exit 2; }
[[ -s "${ADAPTER_PATH}/adapter_model.safetensors" ]] || { echo "Missing adapter: ${ADAPTER_PATH}" >&2; exit 2; }
[[ -s "${INPUT_PATH}" ]] || { echo "Missing test data: ${INPUT_PATH}" >&2; exit 2; }

# If your Python environment needs CUDA library paths, set LD_LIBRARY_PATH
# before launching. Do not mix libraries from unrelated Python environments.
export PYTHONPATH="${REPO_ROOT}/Training:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "${SHARD_ROOT}" "${LOG_ROOT}"

INPUT_PATH="${INPUT_PATH}" MAX_PROBLEMS="${MAX_PROBLEMS}" SELECTED_INPUT="${SELECTED_INPUT}" SHARD_ROOT="${SHARD_ROOT}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path
source = Path(os.environ["INPUT_PATH"])
selected_path = Path(os.environ["SELECTED_INPUT"])
shard_root = Path(os.environ["SHARD_ROOT"])
limit = int(os.environ["MAX_PROBLEMS"])
rows = [line for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
if limit < 0:
    raise ValueError("MAX_PROBLEMS must be non-negative")
if limit > 0:
    rows = rows[:limit]
if len(rows) < 4:
    raise ValueError("Four-GPU runner requires at least four selected problems")
selected_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
for shard in range(4):
    part = rows[shard::4]
    (shard_root / f"shard{shard}.jsonl").write_text("\n".join(part) + ("\n" if part else ""), encoding="utf-8")
print(f"Prepared {len(rows)} problems across four GPU shards.")
PY

run_shard() {
  local variant="$1" gpu="$2" shard="$3"
  local output_dir="${RUN_ROOT}/${variant}_shard${shard}"
  local log_path="${LOG_ROOT}/${variant}_shard${shard}.log"
  local args=(--model "${MODEL_PATH}" --input "${SHARD_ROOT}/shard${shard}.jsonl" --output_dir "${output_dir}" --name "llama_proverqa_${variant}_${SCOPE}_shard${shard}" --num_samples "${NUM_SAMPLES}" --generation_batch_size 1 --max_new_tokens "${MAX_NEW_TOKENS}" --temperature 0.8 --top_p 0.95 --dtype bfloat16 --device_map auto --thinking_mode explicit --no-resume)
  if [[ "${variant}" == "ours" ]]; then args+=(--adapter "${ADAPTER_PATH}"); fi
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" "${REPO_ROOT}/Test/Generation/evaluate.py" "${args[@]}" >"${log_path}" 2>&1
}

merge_variant() {
  local variant="$1"
  local merged_dir="${RUN_ROOT}/${variant}"
  local args=(--output_dir "${merged_dir}" --name "llama_proverqa_${variant}_${SCOPE}" --split all --model "${MODEL_PATH}" --input "${SELECTED_INPUT}" --num_samples "${NUM_SAMPLES}" --shard_dirs "${RUN_ROOT}/${variant}_shard0" "${RUN_ROOT}/${variant}_shard1" "${RUN_ROOT}/${variant}_shard2" "${RUN_ROOT}/${variant}_shard3")
  if [[ "${variant}" == "ours" ]]; then args+=(--adapter "${ADAPTER_PATH}"); fi
  "${PYTHON_BIN}" "${REPO_ROOT}/Test/Generation/merge_generation_shards.py" "${args[@]}" >"${LOG_ROOT}/${variant}_merge.log" 2>&1
  "${PYTHON_BIN}" "${REPO_ROOT}/Test/Generation/summarize_uncertainty_subsets.py" --output_dir "${merged_dir}" >"${LOG_ROOT}/${variant}_subsets.log" 2>&1
}

for variant in base ours; do
  echo "Starting ${variant} evaluation (${SCOPE}) at $(date -Is)"
  pids=()
  for gpu in 0 1 2 3; do run_shard "${variant}" "${gpu}" "${gpu}" & pids+=("$!"); done
  failed=0
  for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
  [[ "${failed}" -eq 0 ]] || { echo "${variant} failed; see ${LOG_ROOT}/${variant}_shard*.log" >&2; exit 1; }
  merge_variant "${variant}"
  echo "Finished ${variant} evaluation at $(date -Is)"
done

RUN_ROOT="${RUN_ROOT}" "${PYTHON_BIN}" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["RUN_ROOT"])
keys = ["avg_at_3", "pass_at_3", "var_no_cascade_micro", "granularity_error_mean", "rule_var_no_cascade_micro"]
print("\nvariant\tAvg@3\tPass@3\tZ3 verified\tRGD\tRule-grounded")
for variant in ("base", "ours"):
    metrics = json.loads((root / variant / "summary.json").read_text(encoding="utf-8"))["metrics"]
    print(variant + "\t" + "\t".join(f"{metrics[key]:.6f}" for key in keys))
print(f"\nReports: {root}")
PY
