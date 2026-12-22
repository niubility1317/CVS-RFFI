"""Source-trained STAR B SG robustness experiment, fixed clean + six-view test."""
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import star_b_iq8192_compact as compact
from . import native_iq_train as train
from . import ra_author_pl as base
from .data import VIEWS, TARGET
from .full_packet_data import LIMIT
from .full_packet_views import native, target_contract
from experiments.star_pamf_practical import training as star

RUN = "20261213-phase1-lora-star-sgfix-e200-s2026092702-r01"
SEED = 2026092702
CACHE = "20261213-phase1-lora-five-direct-m15-r01"


E_SEEDS = {f"20261222-phase1-lora-star-sg100-fresh50-s{s}-r01": s
           for s in (2026092701, 2026092703)}


HOST_RETRY = "20261222-phase1-lora-star-sg100-fresh50-s2026092703-r02"
E_SEEDS[HOST_RETRY] = 2026092703


def row_seed(run_id):
    return E_SEEDS.get(run_id, SEED)


def declaration(run_id=RUN):
    return dict(status="PREDICTIONS_FROZEN", run_id=run_id, seed=row_seed(run_id), variant="star_b",
                views=list(VIEWS), receivers=list(TARGET), per_receiver=LIMIT,
                target_truth_read=False)


@torch.no_grad()
def predict(config, *, run_id=RUN, epochs=200):
    seed = row_seed(run_id)
    if (config["run_id"], config["seed"], config["method"]) != (run_id, seed, "star_b"):
        raise ValueError("Unexpected seven-view STAR job")
    base._numerics()
    target = Path(config["target_root"])
    target_contract(target)
    root = Path(config["run_root"])
    cache = root.parent / CACHE / "full_iq"
    if base._read(cache / "complete.json") != dict(receivers=list(TARGET), views=list(VIEWS[1:]),
                                                    per_rx=LIMIT, truth_read=False):
        raise ValueError("Incomplete practical packet cache")
    row = f"star_b-{seed}"
    folder = root / "F" / row
    meta = base._read(folder / "complete.json")
    if meta["status"] != "SOURCE_FROZEN" or meta["checkpoint"] != "stage1.pt":
        raise ValueError("STAR source row not frozen")
    saved = base._load(folder / "stage1.pt", "cpu")
    for record in (meta, saved):
        if (record["method"] != "star_b" or record["seed"] != seed or record["epoch"] != epochs
                or record["target_reads"] or record["U_truth_reads"]):
            raise ValueError("Invalid source checkpoint")
    model = train.models.build("star_b", config).cuda().eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    out = root / "predictions" / row
    out.mkdir(parents=True, exist_ok=False)
    for rx in TARGET:
        for view in VIEWS:
            clean = view == "clean"
            x = (native(target, rx, LIMIT) if clean else
                 np.load(cache / f"{rx}-{view}.npy", mmap_mode="r", allow_pickle=False))
            if x.shape != (LIMIT, 8192) or x.dtype != np.complex64:
                raise ValueError("Invalid full-packet IQ")
            parts = []
            for start in range(0, LIMIT, 32):
                iq = train.sample_iq(x, slice(start, start + 32), "star_b", "cuda:0")
                y = star.forward(model, iq, bank="clean" if clean else "sg", stochastic=False)[1]
                if y.shape != (len(iq), 10) or not torch.isfinite(y).all():
                    raise FloatingPointError("Invalid STAR logits")
                parts.append(y.argmax(1))
            pred = np.asarray(torch.cat(parts).cpu().tolist(), dtype=np.int16)
            np.save(out / f"{rx}__{view}__direct.npy", pred, allow_pickle=False)
        print("STAR_SEVEN_RX", rx, flush=True)
    base._write(out / "complete.json", declaration(run_id))


def configure():
    compact.configure(aligned=True)
    runner = compact.runner
    runner.RUN = RUN
    star.RECIPE = replace(star.RECIPE, cross_rx_both_views=True)
    star.encode_iq = partial(compact.encode, aligned=True, taper_time=True)
    train.predict = predict
    parent = runner.job_config

    def job_config(runtime, kind):
        cfg = parent(runtime, kind)
        cfg.update(star_time_taper_bins=[80, 96], star_sg_both_draws=True,
                   star_sg_always_active=True)
        return cfg

    runner.job_config = job_config


if __name__ == "__main__":
    configure()
    compact.runner.main()
