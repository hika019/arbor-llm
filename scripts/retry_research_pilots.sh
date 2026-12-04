#!/usr/bin/env bash
# Retry only runs that failed before their first optimizer step, after the
# initial sequential suite exits. Its logs/manifests remain archived separately.
set -uo pipefail
cd /workspace
root=logs/research_mixture_20261204
status="$root/retry_status.tsv"
[[ ! -e "$status" ]] || exit 1
if [[ -n "${1:-}" ]]; then
  while kill -0 "$1" 2>/dev/null; do sleep 5; done
fi
for label in small_19m medium_38m medium_41m large_55m; do
  bash scripts/run_research_pilot.sh run --config "$root/entropy_configs/$label.yaml" > "$root/$label.stdout.log" 2>&1
  printf 'train\t%s\t%s\n' "$label" "$?" >> "$status"
done
bash scripts/run_research_pilot.sh run --config "$root/arbor_baseline.yaml" > "$root/arbor_baseline.stdout.log" 2>&1
printf 'train\tarbor_baseline\t%s\n' "$?" >> "$status"
/workspace/logs/research_20261204/venv/bin/python scripts/select_research_entropy_candidate.py > "$root/entropy_selection.retry.log" 2>&1
if [[ "$?" == 0 ]]; then
  bash scripts/run_research_pilot.sh run --config "$root/arbor_entropy_candidate.yaml" > "$root/arbor_entropy_candidate.stdout.log" 2>&1
  printf 'train\tarbor_entropy_candidate\t%s\n' "$?" >> "$status"
fi
for label in small_19m medium_38m medium_41m large_55m arbor_baseline arbor_entropy_candidate; do
  if [[ -f "$root/$label/latest/model.safetensors" ]]; then
    bash scripts/run_research_pilot.sh evaluate --checkpoint "$root/$label/latest" --output "$root/$label.evaluation.json" > "$root/$label.evaluation.log" 2>&1
    printf 'evaluate\t%s\t%s\n' "$label" "$?" >> "$status"
  fi
done
bash scripts/run_research_pilot.sh audit-sizes --output "$root" > "$root/entropy_sizes_audit.log" 2>&1
printf 'entropy_audit\tall_sizes\t%s\n' "$?" >> "$status"
bash scripts/run_research_pilot.sh run --config logs/research_resume_20261204/entropy_resume.yaml --resume /workspace/logs/research_mixture_20261204/entropy_83m/step_0000000050 > logs/research_resume_20261204/resume.stdout.log 2>&1
printf 'resume\tentropy_83m\t%s\n' "$?" >> "$status"
/workspace/logs/research_20261204/venv/bin/python scripts/summarize_research_pilot.py "$root" > "$root/summary.retry.log" 2>&1
printf 'summary\tall\t%s\n' "$?" >> "$status"
