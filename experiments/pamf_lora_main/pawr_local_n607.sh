#!/usr/bin/env bash
set -euo pipefail
project=$1
out=$2
release=$(cd "$(dirname "$0")/../.." && pwd)
py=/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python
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
    "$py" -u "$entry" pawr_local_study "$project" "$stage" "$side" "$project" "$out" "$@"
}

predict_side() {
    local side=$1 gpu=$2
    export CUDA_VISIBLE_DEVICES=$gpu
    run predict "$side" --panel replay > "$out/$side/predict-replay.log" 2>&1
    for ((i=0;i<180;i++)); do
        if grep -qsx "PAWR_LOCAL_FRESH_READY $side" "$out/$side/prepare.log"; then break; fi
        sleep 4
    done
    grep -qsx "PAWR_LOCAL_FRESH_READY $side" "$out/$side/prepare.log"
    run predict "$side" --panel fresh > "$out/$side/predict-fresh.log" 2>&1
    echo PREDICTION_COMPLETE "$side"
}

cd "$release"
CUDA_VISIBLE_DEVICES= run prepare wisig > "$out/wisig/prepare.log" 2>&1 &
wp=$!
CUDA_VISIBLE_DEVICES= run prepare lora > "$out/lora/prepare.log" 2>&1 &
lp=$!
predict_side wisig 1 > "$out/wisig/controller.log" 2>&1 &
wg=$!
predict_side lora 0 > "$out/lora/controller.log" 2>&1 &
lg=$!
echo LAUNCHED "$wp" "$lp" "$wg" "$lg"
status=0
for pid in "$wp" "$lp" "$wg" "$lg"; do
    wait "$pid" || status=1
done
test "$status" = 0
for side in wisig lora; do
    grep -qx "PREDICTION_COMPLETE $side" "$out/$side/controller.log"
    CUDA_VISIBLE_DEVICES= run score "$side" > "$out/$side/score.log" 2>&1
done
echo ALL_SCORED
