"""One owner for native-I/Q LoRa source training and blind prediction."""
import argparse
from collections import Counter, deque
import os
from pathlib import Path
import subprocess
import sys
import time

from . import native_iq_train as train
from . import ra_author_pl as base
from .native_iq_inputs import METHODS


RUN = "20261205-phase1-lora-native-iq-pl-m5-r01"
SEED = 2026092702


def source_job_config(runtime, kind, method=None):
    if kind not in ("smoke", "train", "predict"):
        raise ValueError("Unknown native-IQ job kind")
    fields = ("run_id", "run_root", "code_commit", "source_root", "satellite_root",
              "u_satellite_root", "ibrff_model_root", "sdg_model_root")
    config = {key: runtime[key] for key in fields}
    if method is not None:
        if method not in METHODS:
            raise ValueError("Unknown comparison method")
        config.update(method=method, seed=SEED)
    elif kind != "smoke":
        raise ValueError("A train or predict job needs a method")
    if kind == "predict":
        config["target_root"] = runtime["target_root"]
    return config


def _job(runtime, kind, method=None, gpu=None):
    root = Path(runtime["run_root"])
    config = source_job_config(runtime, kind, method)
    name = f"{kind}-{method}-{SEED}" if method else kind
    cfg = root / "configs" / f"{name}.json"
    base._write(cfg, config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    log = root / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", encoding="utf-8") as output:
        child = subprocess.Popen([sys.executable, "-u", "-m", runtime["runner"], kind, str(cfg)],
            cwd=runtime["release_root"], env=env, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT)
    print("NATIVE_IQ_JOB", kind, method, SEED, "PID", child.pid, "GPU", gpu, flush=True)
    return child


def dispatch(runtime):
    from .runner import available
    root = Path(runtime["run_root"])
    if runtime["run_id"] != RUN or root.name != RUN or root.parent.name != "runs":
        raise ValueError("Unexpected immutable native-IQ run root")
    root.mkdir(parents=True, exist_ok=False)
    state = root / "state.json"
    pending = deque(("train", method) for method in ("sdg", "riei", "drift", "ibrff", "star_b"))
    completed, failed, active = [], {}, {}
    signatures = Counter()
    try:
        base._write(state, dict(status="SOURCE_SMOKE", completed=[], seeds=[SEED]))
        if _job(runtime, "smoke").wait():
            raise RuntimeError("Real-source no-query checkpoint smoke failed")
        while pending or active:
            for gpu, (child, kind, method) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                del active[gpu]
                row = f"{method}-{SEED}"
                if code:
                    log = root / "logs" / f"{kind}-{row}.log"
                    lines = [line.strip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                             if line.strip()]
                    signature = lines[-1] if lines else f"worker exit {code}"
                    failed[f"{kind}-{row}"] = signature
                    if kind == "train":
                        signatures[signature] += 1
                        if signatures[signature] >= 2:
                            failed["systemic_stop"] = f"Two matching source failures: {signature}"
                            pending = deque(job for job in pending if job[0] == "predict")
                    continue
                if kind == "train":
                    frozen = base._read(root / "F" / row / "complete.json")
                    if frozen["status"] != "SOURCE_FROZEN" or frozen["target_reads"] or frozen["U_truth_reads"]:
                        raise ValueError("Training did not produce a source-only frozen row")
                    pending.appendleft(("predict", method))
                else:
                    completed.append(row)
                print("NATIVE_IQ_JOB_COMPLETE", kind, row, flush=True)
            candidates = [gpu for gpu in runtime["allowed_gpus"] if gpu not in active]
            free = available(candidates, max_compute_processes=runtime["max_compute_processes"],
                             min_free_mib=runtime["min_free_mib"])
            sdg_free = available(free, max_compute_processes=runtime["max_compute_processes"],
                                 min_free_mib=runtime["sdg_min_free_mib"])
            for gpu in free:
                if len(active) >= runtime["max_workers"] or not pending:
                    break
                job = next((item for item in pending if item[1] != "sdg" or gpu in sdg_free), None)
                if job is None:
                    continue
                pending.remove(job)
                kind, method = job
                active[gpu] = (_job(runtime, kind, method, gpu), kind, method)
            base._write(state, dict(status="RUNNING", completed=completed, failed=failed, seeds=[SEED],
                pending=list(pending), active={str(gpu): dict(kind=kind, method=method, pid=child.pid)
                for gpu, (child, kind, method) in active.items()}, target_truth_read=False), update=True)
            if pending or active:
                time.sleep(20)
        base._write(state, dict(status="PREDICTIONS_FROZEN" if not failed else "PARTIAL_FAILED",
            completed=completed, failed=failed, seeds=[SEED], target_truth_read=False), update=True)
    except Exception as error:
        base._write(state, dict(status="FAILED", error=str(error), completed=completed,
            failed=failed, seeds=[SEED]), update=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("dispatch", "smoke", "train", "predict"))
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    config = base._read(args.runtime)
    if args.kind == "dispatch":
        return dispatch(config)
    if args.kind in ("train", "predict"):
        import torch
        # Leave room for other owners even if a batch needs more memory than expected.
        torch.cuda.set_per_process_memory_fraction(.25 if config["method"] == "sdg" else .125, 0)
    return {"smoke": train.smoke, "train": train.train, "predict": train.predict}[args.kind](config)


if __name__ == "__main__":
    main()
