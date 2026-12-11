#!/usr/bin/env bash
# Execute one immutable PAWR source study on the existing N607 environment.
set -euo pipefail
project=$1
output=$2
previous=${3:-}
release=$(cd "$(dirname "$0")/../.." && pwd)
py=/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python
launch=$release/experiments/pamf_lora_main/pawr_regret_launch.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=
for archive in cvs_F_supcon50_clean_20261016_r02 cvs_SIGTIME_RDrop_AF50_20261015_r02 \
  cvs_SIGTIME_t2_locked_tailavg_sourcefold_20261015_r01 cvs_SIGTIME_evidence_responsibility_train20_20261015_r02 \
  pamf_stage2_inference_20261021_r01; do
    dir=$project/releases/$archive
    PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$dir:$dir/code"
done

run() {
    local stage=$1 side=$2
    shift 2
    "$py" -u "$launch" "$project" "$stage" "$side" "$project" "$output" "$@"
}

worker() {
    local side=$1 gpu=$2 panel i
    export CUDA_VISIBLE_DEVICES=$gpu
    if [[ -n "$previous" ]]; then
        # The original workers retain ownership of their fit and first three panels.
        for ((i=0;i<360;i++)); do
            if grep -qs "^PAWR_REGRET_PREDICTION_FROZEN $side parent_fresh$" "$previous/$side/predict-parent_fresh.log"; then break; fi
            sleep 5
        done
        grep -qs "^PAWR_REGRET_FIT_FROZEN $side " "$previous/$side/fit.log"
        for panel in panel0 panel1 parent_fresh; do
            grep -qx "PAWR_REGRET_PREDICTION_FROZEN $side $panel" "$previous/$side/predict-$panel.log"
        done
        cp "$previous/$side/"{policy.pt,train.json,panel0.npz,panel1.npz,parent_fresh.npz} "$output/$side/"
    else
        run fit "$side" > "$output/$side/fit.log" 2>&1
        for panel in panel0 panel1 parent_fresh; do
            run predict "$side" --panel "$panel" > "$output/$side/predict-$panel.log" 2>&1
        done
    fi
    for ((i=0;i<180;i++)); do
        if grep -qsx "PAWR_REGRET_FRESH_READY $side" "$output/$side/prepare.log"; then break; fi
        sleep 4
    done
    grep -qsx "PAWR_REGRET_FRESH_READY $side" "$output/$side/prepare.log"
    test -s "$output/$side/fresh/manifest.npz"
    run predict "$side" --panel fresh > "$output/$side/predict-fresh.log" 2>&1
    echo PREDICTION_COMPLETE "$side"
}

cd "$release"
test -d "$output/wisig" && test -d "$output/lora"
CUDA_VISIBLE_DEVICES= run prepare wisig > "$output/wisig/prepare.log" 2>&1 &
pw=$!
CUDA_VISIBLE_DEVICES= run prepare lora > "$output/lora/prepare.log" 2>&1 &
pl=$!
worker wisig 1 > "$output/wisig/controller.log" 2>&1 &
ww=$!
worker lora 0 > "$output/lora/controller.log" 2>&1 &
wl=$!
echo LAUNCHED "$pw" "$pl" "$ww" "$wl"
status=0
for owned in "$pw" "$pl" "$ww" "$wl"; do
    wait "$owned" || status=1
done
[[ $status == 0 ]]
for side in wisig lora; do
    grep -qx "PREDICTION_COMPLETE $side" "$output/$side/controller.log"
    CUDA_VISIBLE_DEVICES= run score "$side" > "$output/$side/score.log" 2>&1
done
echo ALL_SCORED
