#!/usr/bin/env bash
set -euo pipefail
project=$1
out=$2
phase=$3
wisig_gpu=${4:-4}
lora_gpu=${5:-0}
flags=()
if [[ "$phase" = focused ]]; then
    phase=train
    flags+=(--focused)
fi
release=$(cd "$(dirname "$0")/../.." && pwd)
py=/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python
entry=$release/experiments/pamf_lora_main/pawr_consistency_launch.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=
for name in cvs_F_supcon50_clean_20261016_r02 cvs_SIGTIME_RDrop_AF50_20261015_r02 \
  cvs_SIGTIME_t2_locked_tailavg_sourcefold_20261015_r01 cvs_SIGTIME_evidence_responsibility_train20_20261015_r02 \
  pamf_stage2_inference_20261021_r01; do
    dir=$project/releases/$name
    PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$dir:$dir/code"
done
[[ $phase = audit || $phase = train ]]
run() {
    local stage=$1 side=$2
    shift 2
    "$py" -u "$entry" "pawr_consistency_$phase" "$project" "$stage" "$side" "$project" "$out" "${flags[@]}" "$@"
}

worker() {
    local side=$1 gpu=$2 panel i
    export CUDA_VISIBLE_DEVICES=$gpu
    if [[ "$phase" = audit ]]; then
        run calibrate "$side" > "$out/$side/calibrate.log" 2>&1
        for panel in replay fresh; do
            run predict "$side" --panel "$panel" > "$out/$side/predict-$panel.log" 2>&1
        done
    else
        run fit "$side" > "$out/$side/fit.log" 2>&1
        for ((i=0;i<180;i++)); do
            if grep -qsx "PAWR_CONSISTENCY_HELD_READY $side" "$out/$side/prepare.log"; then break; fi
            sleep 4
        done
        grep -qsx "PAWR_CONSISTENCY_HELD_READY $side" "$out/$side/prepare.log"
        for panel in hold0 hold1; do
            run predict "$side" --panel "$panel" > "$out/$side/predict-$panel.log" 2>&1
        done
    fi
    echo PREDICTION_COMPLETE "$side"
}
cd "$release"
pids=()
if [[ "$phase" = train ]]; then
    audit=$project/runs/20261211-phase1-pawr-consistency-audit-lora-wisig-s2026121301-r01
    grep -qx ALL_SCORED "$audit/controller.log"
    for side in wisig lora; do
        grep -qx "PAWR_CONSISTENCY_AUDIT_TRUTH_LAST $side" "$audit/$side/score.log"
        CUDA_VISIBLE_DEVICES= run prepare "$side" > "$out/$side/prepare.log" 2>&1 &
        pids+=("$!")
    done
fi
worker wisig "$wisig_gpu" > "$out/wisig/controller.log" 2>&1 &
pids+=("$!")
worker lora "$lora_gpu" > "$out/lora/controller.log" 2>&1 &
pids+=("$!")
echo LAUNCHED "${pids[@]}"
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
test "$status" = 0
for side in wisig lora; do
    grep -qx "PREDICTION_COMPLETE $side" "$out/$side/controller.log"
    CUDA_VISIBLE_DEVICES= run score "$side" > "$out/$side/score.log" 2>&1
done
echo ALL_SCORED
