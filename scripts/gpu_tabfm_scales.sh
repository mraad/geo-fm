#!/usr/bin/env bash
# Run from the GPU host project root inside tmux.
set -euo pipefail
run=scale-run
mkdir -p "$run"/{logs,checkpoints,evaluation}
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=(nc-env/bin/python -u -m geofm.train_tabfm_scales)
rates=(0.0001 0.0003 0.001)
cases=(clearwater_binary election_binary synthetic_binary places_continuous pm25_continuous sdoh_continuous seattle_continuous synthetic_continuous)
trap 'jobs -pr | xargs -r kill || true' EXIT
group_wait() {
  local rc=0 pid
  for pid in "$@"; do wait "$pid" || rc=1; done
  return "$rc"
}
if [[ ! -e "$run/start" ]]; then date +%s > "$run/start"; fi
start=$(cat "$run/start")
stage_end=$((start + 16*3600))
echo "$(date -u) training and controls"
training=()
controls=()
gpu=0
for task in binary continuous; do
  for lr in "${rates[@]}"; do
    dest="$run/checkpoints/$task-$lr"
    CUDA_VISIBLE_DEVICES=$gpu timeout "$((stage_end - $(date +%s)))s" "${py[@]}" "$task" --lr "$lr" --out "$dest" >> "$run/logs/$task-$lr.log" 2>&1 &
    training+=("$!")
    gpu=$((gpu+1))
  done
done
for task in binary continuous; do
  files=()
  for case in "${cases[@]}"; do
    if [[ $case == *_"$task" ]]; then files+=("results/arcpy_cases/${case}_s0.csv"); fi
  done
  CUDA_VISIBLE_DEVICES=$gpu "${py[@]}" "$task" --cases "${files[@]}" --out "$run/evaluation/control" >> "$run/logs/control-$task.log" 2>&1 &
  controls+=("$!")
  gpu=$((gpu+1))
done
# A timed-out candidate remains eligible only if it saved a validated checkpoint.
for pid in "${training[@]}"; do
  rc=0; wait "$pid" || rc=$?
  if [[ $rc != 0 && $rc != 124 ]]; then echo "Training worker failed ($rc)"; exit 1; fi
done
wait "${controls[0]}"
echo "$(date -u) scoring validation-selected scales"
score_case() {
  local gpu=$1 case=$2 task=${2##*_}
  local best=()
  for lr in "${rates[@]}"; do best+=("$run/checkpoints/$task-$lr/best.pt"); done
  CUDA_VISIBLE_DEVICES=$gpu "${py[@]}" "$task" --best-of "${best[@]}" --cases "results/arcpy_cases/${case}_s0.csv" --out "$run/evaluation/scales" >> "$run/logs/scales-$case.log" 2>&1
}
# Release training GPUs to scoring while the longer regression control runs.
scoring=()
for gpu in 0 1 2 3 4 5 6; do
  score_case "$gpu" "${cases[gpu]}" &
  scoring+=("$!")
done
wait "${controls[1]}"
score_case 7 "${cases[7]}" &
scoring+=("$!")
group_wait "${scoring[@]}"
echo "$(date -u) GPU evaluation complete"
