
#!/usr/bin/env bash
set -euo pipefail

script_path="your_script_dir/encoding.py"
input_json="your_data_dir/MIMIC-IV.json"
model_path="your_model_dir/triage_model_8b"

# 编码参数
max_length=3072
batch_size=16

# 第20、21、22、23、24层平均融合
eval_layer=24
layer_window=4
layer_mixing="avg"

force_device="cuda:2"

declare -A output_jsonl_map=(
  ["s"]="your_output_dir/triage_embed_soap_s.jsonl"
  ["o"]="your_output_dir/triage_embed_soap_o.jsonl"
  ["a"]="your_output_dir/triage_embed_soap_a.jsonl"
  ["p"]="your_output_dir/triage_embed_soap_p.jsonl"
)

soap_modes=("s" "o" "a" "p")

[[ -f "$script_path" ]] || {
  echo "[ERROR] Script not found: $script_path"
  exit 1
}

[[ -f "$input_json" ]] || {
  echo "[ERROR] Input not found: $input_json"
  exit 1
}

[[ -d "$model_path" ]] || {
  echo "[ERROR] Model dir not found: $model_path"
  exit 1
}

echo "[INFO] Model: $model_path"
echo "[INFO] GPU: $force_device"
echo "[INFO] eval_layer=$eval_layer"
echo "[INFO] layer_window=$layer_window"
echo "[INFO] layer_mixing=$layer_mixing"
echo "[INFO] Fusion layers: $((eval_layer-layer_window)) to $eval_layer"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<not set>}"

total=${#soap_modes[@]}
idx=1

for soap_mode in "${soap_modes[@]}"; do

  output_jsonl="${output_jsonl_map[$soap_mode]:-}"

  [[ -n "$output_jsonl" ]] || {
    echo "[ERROR] Missing output for soap_mode=$soap_mode"
    exit 1
  }

  output_dir="$(dirname "$output_jsonl")"
  mkdir -p "$output_dir"

  log_file="${output_dir}/log_${soap_mode}.txt"

  echo "========================================"
  echo "[$idx/$total] SOAP mode: $soap_mode"
  echo "Output: $output_jsonl"
  echo "Layers: $((eval_layer-layer_window))-$eval_layer"
  echo "========================================"

  cmd=(
    python "$script_path"
    --input_json "$input_json"
    --output_jsonl "$output_jsonl"
    --model_path "$model_path"
    --max_length "$max_length"
    --batch_size "$batch_size"
    --eval_layer "$eval_layer"
    --layer_window "$layer_window"
    --layer_mixing "$layer_mixing"
    --normalize
    --fp16
    --force_device "$force_device"
    --soap_mode "$soap_mode"
  )

  {
    echo "[START] $(date)"
    printf 'cmd: '
    printf '%q ' "${cmd[@]}"
    echo
    echo "----------------------------------------"
  } > "$log_file"

  if "${cmd[@]}" 2>&1 | tee -a "$log_file"; then
    exit_status=0
  else
    exit_status=${PIPESTATUS[0]}
    [[ "$exit_status" -ne 0 ]] || exit_status=1
  fi

  {
    echo "----------------------------------------"
    echo "[END] $(date) | exit_status=$exit_status"
  } >> "$log_file"

  if [[ "$exit_status" -ne 0 ]]; then
    echo "[FATAL] Failed: soap_mode=$soap_mode"
    exit "$exit_status"
  fi

  idx=$((idx + 1))
done

echo "[INFO] All SOAP encoding tasks finished."
