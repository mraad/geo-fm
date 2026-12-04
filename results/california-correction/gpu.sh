#!/bin/bash
set -eu
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/spatial-logit-run/dpt-lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gpu=0
pids=()
for scheme in external contiguous; do
  folds=5
  if [[ $scheme == contiguous ]]; then folds=3; fi
  dir=california-residual-run/$scheme
  mkdir -p "$dir"
  for ((outer=0;outer<folds;outer++)); do
    CUDA_VISIBLE_DEVICES=$gpu nc-env/bin/python -u -m geofm.bench_residual "results/$scheme-tabdpt/cases/california_continuous_s0.csv" "$outer" "$dir" > "$dir/outer$outer.log" 2>&1 &
    pids+=("$!")
    gpu=$((gpu+1))
  done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "$status" > california-residual-run/status
exit "$status"
