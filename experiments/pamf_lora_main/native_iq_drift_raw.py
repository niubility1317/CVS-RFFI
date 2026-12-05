"""Single-seed DRIFT with its raw paper separation loss."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from . import cis_comparison_train as common
from . import native_iq_models as models
from . import native_iq_run as original
from . import native_iq_train as train
from . import ra_author_pl as base


RUN = "20261205-phase1-lora-drift-raw-pl-s2026092702-r05"
SEED = 2026092702
BUDGET = (100, 32, .0001, 1)
METHOD = "drift"
SEPARATION_WEIGHT = .02
PL_WEIGHT = 1.
RX_CE_WEIGHT = 1.


def job_config(runtime, kind):
    config = original.source_job_config(runtime, kind, METHOD)
    config.update(drift_separation="raw_negative_squared_distance_sum", drift_lambda_mse=SEPARATION_WEIGHT,
                  drift_lambda_center=.01, drift_lambda_grl=1., drift_pl_weight=PL_WEIGHT,
                  drift_rx_ce_weight=RX_CE_WEIGHT,
                  gpu_memory_fraction=.125)
    return config


def smoke(config):
    """Exercise the actual raw-separation objective on real source samples."""
    train.configure_common()
    base._numerics()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    data, satellite = common._source(config)
    indices = np.arange(32)
    x, y, rx = data["L_s"]
    model = models.build(METHOD, config).cuda()
    clean = train.sample_iq(x, indices, METHOD, "cuda:0")
    sat = train.sample_iq(satellite[0], indices, METHOD, "cuda:0")
    unlabeled = train.sample_iq(data["U_s"][0], indices, METHOD, "cuda:0")
    labels = base._tensor_labels(y[indices], "cuda:0")
    receivers = base._tensor_labels(rx[indices], "cuda:0")
    optimizer, encoder = train._optimizers(model, METHOD, BUDGET[2])
    threshold = common.THRESHOLD
    common.THRESHOLD = 0.
    try:
        loss, accepted = paper_step(model, METHOD, clean, None, sat, labels, receivers,
                                    unlabeled, optimizer, encoder, 1, None)
    finally:
        common.THRESHOLD = threshold
    if accepted != len(indices):
        raise ValueError("Raw-DRIFT smoke must exercise all accepted U samples")
    out = Path(config["run_root"]) / "smoke"
    out.mkdir(parents=True, exist_ok=False)
    path = out / "drift.pt"
    torch.save(dict(state_dict=model.state_dict(), target_reads=0, U_truth_reads=0), path)
    restored = models.build(METHOD, config).cuda().eval()
    restored.load_state_dict(base._load(path, "cuda:0")["state_dict"], strict=True)
    with torch.no_grad():
        logits = models.identity(restored, METHOD, clean)
    if logits.shape != (32, 10) or not torch.isfinite(logits).all():
        raise ValueError("Raw-DRIFT checkpoint smoke failed")
    base._write(out / "complete.json", dict(status="PASS", input=list(clean.shape),
        loss=float(loss), accepted=int(accepted), smoke_pl_threshold=0., training_pl_threshold=threshold,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        target_reads=0, U_truth_reads=0))
    print("DRIFT_RAW_SOURCE_SMOKE_PASS", flush=True)


_component_sums = {}
_component_batches = 0


def paper_step(model, method, clean, augmented, satellite, labels, receivers, unlabeled,
               optimizer, encoder_optimizer, stage, tool):
    """DRIFT raw negative squared-distance loss plus registered source additions."""
    global _component_batches
    if method != METHOD or stage != 1 or encoder_optimizer is not None:
        raise ValueError("Raw-DRIFT objective accepts its own single stage only")
    from baselines.drift.losses import compute_drift_loss
    from torch.nn import functional as F
    import json

    model.train()
    optimizer.zero_grad(set_to_none=True)
    x = models.input_for(METHOD, clean)
    parts = compute_drift_loss(model(x), labels, receivers, lambda_grl=1., lambda_center=.01,
        lambda_mse=SEPARATION_WEIGHT, normalize_features_for_mse=False, mse_reduction="sum",
        mse_cap=0., center_mode="batch")
    sat = .5 * F.cross_entropy(models.identity(model, METHOD, satellite), labels, label_smoothing=.01)
    pl, accepted = (common._pseudo(model, METHOD, unlabeled) if unlabeled is not None
                    else (parts["loss"].new_zeros(()), 0))
    loss = parts["loss"] + (RX_CE_WEIGHT - 1.) * parts["loss_ce_rx"] + sat + PL_WEIGHT * pl
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite raw-DRIFT objective")
    loss.backward()
    optimizer.step()
    values = {"tx_ce": parts["loss_ce_tx"], "rx_ce": parts["loss_ce_rx"],
              "rx_ce_weighted": RX_CE_WEIGHT * parts["loss_ce_rx"],
              "grl": parts["loss_grl"], "center_weighted": .01 * parts["loss_center"],
              "separation_weighted": SEPARATION_WEIGHT * parts["loss_mse"],
              "satellite_ce_weighted": sat, "pl_weighted": PL_WEIGHT * pl,
              "z_tx_norm": parts["z_tx_norm"], "z_rx_norm": parts["z_rx_norm"]}
    for name, value in values.items():
        _component_sums[name] = _component_sums.get(name, 0.) + float(value.detach())
    _component_batches += 1
    if _component_batches == 88:
        means = {name: value / _component_batches for name, value in _component_sums.items()}
        print("DRIFT_RAW_COMPONENT_MEANS", json.dumps(means, allow_nan=False, sort_keys=True), flush=True)
        _component_sums.clear()
        _component_batches = 0
    return float(loss.detach()), accepted


def _job(runtime, kind, gpu):
    root = Path(runtime["run_root"])
    config = job_config(runtime, kind)
    name = f"{kind}-{METHOD}-{SEED}"
    cfg = root / "configs" / f"{name}.json"
    base._write(cfg, config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    path = root / "logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        child = subprocess.Popen([sys.executable,"-u","-m",runtime["runner"],kind,str(cfg)],
            cwd=runtime["release_root"],env=env,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT)
    print("NATIVE_IQ_SINGLE_JOB",METHOD,kind,child.pid,"GPU",gpu,flush=True)
    return child


def _wait_gpu(runtime, state, step):
    from .runner import available
    while True:
        gpus = available(runtime["allowed_gpus"], max_compute_processes=runtime["max_compute_processes"],
                         min_free_mib=runtime["min_free_mib"])
        if gpus:
            return gpus[0]
        base._write(state, dict(status="WAITING_GPU", step=step, seeds=[SEED], completed=[]), update=True)
        time.sleep(20)


def dispatch(runtime):
    root = Path(runtime["run_root"])
    if runtime["run_id"] != RUN or root.name != RUN or root.parent.name != "runs":
        raise ValueError("Unexpected immutable native-IQ single-row run root")
    root.mkdir(parents=True, exist_ok=False)
    state = root / "state.json"
    try:
        gpu = _wait_gpu(runtime,state,"smoke")
        child = _job(runtime,"smoke",gpu)
        base._write(state,dict(status="SOURCE_SMOKE",gpu=gpu,pid=child.pid,seeds=[SEED],completed=[]),update=True)
        if child.wait():
            raise RuntimeError("Native-IQ actual-source GPU smoke failed")
        for kind in ("train","predict"):
            gpu = _wait_gpu(runtime,state,kind)
            child = _job(runtime,kind,gpu)
            base._write(state,dict(status="RUNNING",step=kind,gpu=gpu,pid=child.pid,
                seeds=[SEED],completed=[],target_truth_read=False),update=True)
            if child.wait():
                raise RuntimeError(f"Native-IQ {kind} worker failed")
        base._write(state,dict(status="PREDICTIONS_FROZEN",seeds=[SEED],
            completed=[f"{METHOD}-{SEED}"],target_truth_read=False),update=True)
    except Exception as error:
        base._write(state,dict(status="FAILED",error=str(error),seeds=[SEED],completed=[]),update=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("dispatch","smoke","train","predict"))
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    config = base._read(args.runtime)
    common._step = paper_step
    if args.kind == "dispatch":
        return dispatch(config)
    torch.cuda.set_per_process_memory_fraction(config.get("gpu_memory_fraction", .25),0)
    train.BUDGETS[METHOD] = BUDGET
    return {"smoke":smoke,"train":train.train,"predict":train.predict}[args.kind](config)


if __name__ == "__main__":
    main()
