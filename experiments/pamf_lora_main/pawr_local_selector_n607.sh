#!/usr/bin/env bash
set -euo pipefail
project=$1
out=$2
release=$(cd "$(dirname "$0")/../.." && pwd)
py=/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python
stage1=$project/runs/20261211-phase1-pawr-local-alignment-oracle-lora-wisig-s2026121281-r01
entry=$release/experiments/pamf_lora_main/pawr_local_launch.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=
for name in cvs_F_supcon50_clean_20261016_r02 cvs_SIGTIME_RDrop_AF50_20261015_r02 \
  cvs_SIGTIME_t2_locked_tailavg_sourcefold_20261015_r01 cvs_SIGTIME_evidence_responsibility_train20_20261015_r02 \
  pamf_stage2_inference_20261021_r01; do
    dir=$project/releases/$name
    PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$dir:$dir/code"
done

run() {
    local stage=$1 side=$2
    shift 2
    "$py" -u "$entry" pawr_local_selector "$project" "$stage" "$side" "$project" "$out" "$@"
}

side_fit() {
    local side=$1 gpu=$2
    export CUDA_VISIBLE_DEVICES=$gpu
    run fit "$side" > "$out/$side/fit.log" 2>&1
    for ((i=0;i<180;i++)); do
        if grep -qsx "PAWR_ALIGNED_VALIDATION_READY $side" "$out/$side/prepare.log"; then break; fi
        sleep 4
    done
    grep -qsx "PAWR_ALIGNED_VALIDATION_READY $side" "$out/$side/prepare.log"
    run predict "$side" --panel hold0 > "$out/$side/predict-hold0.log" 2>&1
    run predict "$side" --panel hold1 > "$out/$side/predict-hold1.log" 2>&1
    echo PREDICTION_COMPLETE "$side"
}

# The launch controller checks the independent diagnostic; fit reads only same-side U.
grep -qx ALL_SCORED "$stage1/controller.log"
cd "$release"
pids=()
active=()
for side in wisig lora; do
    if ! grep -qx "PAWR_LOCAL_TRUTH_LAST $side PASSES" "$stage1/$side/score.log"; then
        continue
    fi
    active+=("$side")
    mkdir "$out/$side"
    if [[ "$side" = wisig ]]; then gpu=1; else gpu=0; fi
    CUDA_VISIBLE_DEVICES= run prepare "$side" > "$out/$side/prepare.log" 2>&1 &
    pids+=("$!")
    side_fit "$side" "$gpu" > "$out/$side/controller.log" 2>&1 &
    pids+=("$!")
done
(( ${#active[@]} > 0 ))
echo LAUNCHED "${pids[@]}" "${active[@]}"
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
test "$status" = 0
for side in "${active[@]}"; do
    grep -qx "PREDICTION_COMPLETE $side" "$out/$side/controller.log"
    CUDA_VISIBLE_DEVICES= run score "$side" > "$out/$side/score.log" 2>&1
done
echo ALL_SCORED
