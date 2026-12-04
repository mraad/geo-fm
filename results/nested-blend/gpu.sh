#!/bin/bash
set -eu
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/spatial-logit-run/dpt-lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p nested-blend-run
gpu=0
pids=()
for case in ecuador_binary chicago_binary; do
  for outer in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$gpu nc-env/bin/python -u -m geofm.bench_nested_blend "results/contiguous-tabdpt/cases/${case}_s0.csv" "$outer" nested-blend-run/inner > "nested-blend-run/$case-$outer.log" 2>&1 &
    pids+=("$!")
    gpu=$((gpu+1))
  done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "$status" > nested-blend-run/status
exit "$status"
