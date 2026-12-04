#!/usr/bin/env bash
# Sequential short real-data pilots. Never run GPU experiments concurrently.
set -uo pipefail
cd /workspace
export PATH="/workspace/logs/research_20261204/venv/bin:/workspace/.python/py313/bin:$PATH"
export PYTHONPATH=/workspace
export PYTHONUNBUFFERED=1
export HF_HOME=/workspace/logs/research_20261204/hf
export ARBOR_TORCH_EXTENSIONS_DIR=/workspace/logs/research_20261204/extensions
root=logs/research_mixture_20261204
status="$root/suite_status.tsv"
if [[ -e "$status" ]]; then
  printf 'Refusing to overwrite an existing suite status\n' >&2
  exit 1
fi
if [[ -n "${1:-}" ]]; then
  printf 'Waiting for existing pilot PID %s\n' "$1"
  while kill -0 "$1" 2>/dev/null; do sleep 5; done
fi
for label in baseline_83m small_19m medium_38m medium_41m large_55m; do
  bash scripts/run_research_pilot.sh run --config "$root/entropy_configs/$label.yaml" > "$root/$label.stdout.log" 2>&1
  printf 'train\t%s\t%s\n' "$label" "$?" >> "$status"
done
if [[ -f "$root/entropy_83m/latest/model.safetensors" ]]; then
  for label in arbor_baseline arbor_local_bf16 arbor_static; do
    bash scripts/run_research_pilot.sh run --config "$root/$label.yaml" > "$root/$label.stdout.log" 2>&1
    printf 'train\t%s\t%s\n' "$label" "$?" >> "$status"
  done
  python scripts/select_research_entropy_candidate.py > "$root/entropy_selection.log" 2>&1
  if [[ "$?" == 0 ]]; then
    bash scripts/run_research_pilot.sh run --config "$root/arbor_entropy_candidate.yaml" > "$root/arbor_entropy_candidate.stdout.log" 2>&1
    printf 'train\tarbor_entropy_candidate\t%s\n' "$?" >> "$status"
  fi
fi
for label in entropy_83m small_19m medium_38m medium_41m large_55m arbor_baseline arbor_local_bf16 arbor_static arbor_entropy_candidate; do
  if [[ -f "$root/$label/latest/model.safetensors" ]]; then
    bash scripts/run_research_pilot.sh evaluate --checkpoint "$root/$label/latest" --output "$root/$label.evaluation.json" > "$root/$label.evaluation.log" 2>&1
    printf 'evaluate\t%s\t%s\n' "$label" "$?" >> "$status"
  fi
done
for dtype in fp32 bf16; do
  if [[ -f "$root/entropy_83m/latest/model.safetensors" ]]; then
    python scripts/audit_entropy_context.py --checkpoint "$root/entropy_83m/latest" --device cuda --dtype "$dtype" --output "$root/entropy_context_$dtype.json" > "$root/entropy_context_$dtype.log" 2>&1
    printf 'entropy_audit\t%s\t%s\n' "$dtype" "$?" >> "$status"
  fi
done
python scripts/summarize_research_pilot.py "$root" > "$root/summary.stdout.log" 2>&1
printf 'summary\tall\t%s\n' "$?" >> "$status"
