"""Single-seed SDG full-packet batch-32 source adjustment and blind test."""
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


RUN = "20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02"
SEED = 2026092702
BUDGET = (200, 32, .001, 1)
METHOD = "sdg"


def job_config(runtime, kind):
    return original.source_job_config(runtime, kind, "sdg")


def smoke(config):
    """Test the actual batch-32 source objective and checkpoint on the chosen GPU."""
    train.configure_common()
    base._numerics()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    data, satellite = common._source(config)
    indices = np.arange(32)
    x, y, rx = data["L_s"]
    model = models.build("sdg", config).cuda()
    clean = train.sample_iq(x, indices, "sdg", "cuda:0")
    aug = train._sdg_augment(x, indices, "cuda:0")
    sat = train.sample_iq(satellite[0], indices, "sdg", "cuda:0")
    unlabeled = train.sample_iq(data["U_s"][0], indices, "sdg", "cuda:0")
    labels = base._tensor_labels(y[indices], "cuda:0")
    receivers = base._tensor_labels(rx[indices], "cuda:0")
    tool = common._native_tools("sdg", config).cuda()
    optimizer, encoder = train._optimizers(model, "sdg", BUDGET[2])
    # Exercise the higher-memory accepted-U branch even for a random model.
    # The actual training threshold remains fixed at 0.95.
    threshold = common.THRESHOLD
    common.THRESHOLD = 0.
    try:
        loss, accepted = common._step(model, "sdg", clean, aug, sat, labels, receivers,
                                       unlabeled, optimizer, encoder, 1, tool)
    finally:
        common.THRESHOLD = threshold
    if accepted != len(indices):
        raise ValueError("Batch-32 accepted-PL smoke did not exercise all U samples")
    out = Path(config["run_root"]) / "smoke"
    out.mkdir(parents=True, exist_ok=False)
    path = out / "sdg.pt"
    torch.save(dict(state_dict=model.state_dict(), target_reads=0, U_truth_reads=0), path)
    restored = models.build("sdg", config).cuda().eval()
    restored.load_state_dict(base._load(path, "cuda:0")["state_dict"], strict=True)
    with torch.no_grad():
        logits = models.identity(restored, "sdg", clean)
    if logits.shape != (32, 10) or not torch.isfinite(logits).all():
        raise ValueError("Batch-32 SDG source checkpoint smoke failed")
    base._write(out / "complete.json", dict(status="PASS", input=list(clean.shape),
        loss=float(loss), accepted=int(accepted), smoke_pl_threshold=0., training_pl_threshold=threshold,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        target_reads=0, U_truth_reads=0))
    print("SDG_B32_SOURCE_SMOKE_PASS", flush=True)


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
    print("SDG_B32_JOB",kind,child.pid,"GPU",gpu,flush=True)
    return child


def _wait_gpu(runtime, state, step):
    from .runner import available
    while True:
        gpus = available(runtime["allowed_gpus"], max_compute_processes=runtime["max_compute_processes"],
                         min_free_mib=runtime["min_free_mib"])
        if gpus:
            if runtime.get("prefer_idle_gpu") and len(gpus) > 1:
                stats = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free",
                     "--format=csv,noheader,nounits"], text=True)
                load = {}
                for line in stats.splitlines():
                    index, busy, free = line.split(",")
                    load[int(index)] = (int(busy), -int(free))
                return min(gpus, key=load.get)
            return gpus[0]
        base._write(state, dict(status="WAITING_GPU", step=step, seeds=[SEED], completed=[]), update=True)
        time.sleep(20)


def dispatch(runtime):
    root = Path(runtime["run_root"])
    if runtime["run_id"] != RUN or root.name != RUN or root.parent.name != "runs":
        raise ValueError("Unexpected immutable SDG batch-32 run root")
    root.mkdir(parents=True, exist_ok=False)
    state = root / "state.json"
    try:
        gpu = _wait_gpu(runtime,state,"smoke")
        child = _job(runtime,"smoke",gpu)
        base._write(state,dict(status="SOURCE_SMOKE",gpu=gpu,pid=child.pid,seeds=[SEED],completed=[]),update=True)
        if child.wait():
            raise RuntimeError("Batch-32 actual-source GPU smoke failed")
        for kind in ("train","predict"):
            gpu = _wait_gpu(runtime,state,kind)
            child = _job(runtime,kind,gpu)
            base._write(state,dict(status="RUNNING",step=kind,gpu=gpu,pid=child.pid,
                seeds=[SEED],completed=[],target_truth_read=False),update=True)
            if child.wait():
                raise RuntimeError(f"SDG batch-32 {kind} worker failed")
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
    if args.kind == "dispatch":
        return dispatch(config)
    torch.cuda.set_per_process_memory_fraction(config.get("gpu_memory_fraction", .25),0)
    train.BUDGETS["sdg"] = BUDGET
    return {"smoke":smoke,"train":train.train,"predict":train.predict}[args.kind](config)


if __name__ == "__main__":
    main()
