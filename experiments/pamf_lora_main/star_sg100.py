"""Matched LoRa STAR B runs. The clean path always uses the original aligned input."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import sys

import torch

from . import star_sgfix as fix
from .star_sg_diversity import MODES
from . import star_b_iq8192_compact as compact
from . import native_iq_train as train
from experiments.star_pamf_practical import training as star

RUNS = {f"20261215-phase1-lora-star-sg100-{v}-s2026092702-r01": v
        for v in ("anchor", "joint", "filter", "noise", *MODES)}
RUNS.update(dict.fromkeys(fix.E_SEEDS, "fresh50"))


def balance_pl(recipe, mode):
    """Reallocate the two PL coefficients at fixed total mass and cap."""
    if mode not in ("plmatch", "plequal"):
        return recipe
    ratio = recipe.satellite_ce_weight if mode == "plmatch" else 1.0
    total = recipe.pseudo_weight * (1.0 + recipe.pseudo_sg_weight)
    return replace(recipe, pseudo_weight=total / (1.0 + ratio), pseudo_sg_weight=ratio)


def configure(run_id):
    mode = RUNS[run_id]
    compact.configure(aligned=True)
    runner = compact.runner
    runner.RUN = run_id
    runner.SEED = compact.warm.SEED = compact.warm.original.SEED = fix.row_seed(run_id)
    joint = mode != "anchor"
    taper = mode in ("filter", "noise") or mode in MODES
    star.RECIPE = replace(star.RECIPE, epochs=100, frozen_teacher_epoch=40,
                          labeled_ce_ramp_end=55, smooth_lr_end=100, average_from=76,
                          cross_rx_both_views=joint)
    star.RECIPE = balance_pl(star.RECIPE, mode)
    if taper:
        star.encode_sg = partial(compact.encode, aligned=True, taper_time=True)
    train.predict = partial(fix.predict, run_id=run_id, epochs=100)
    parent = runner.job_config

    def job_config(runtime, kind):
        cfg = parent(runtime, kind)
        cfg.update(star_sg100=mode, star_frozen_teacher_epoch=40, star_labeled_ce_ramp_end=55,
                   star_sg_both_draws=joint, star_sg_always_active=joint,
                   star_sg_taper_bins=[80, 96] if taper else None,
                   star_sg_noise_db=[30, 40] if mode == "noise" else None,
                   star_cache_source_iq=True, gpu_memory_fraction=.32)
        if run_id == fix.HOST_RETRY:
            cfg["star_host_iq_cache"] = True
        if mode in MODES:
            cfg.update(star_fresh_probability=MODES[mode], star_fresh_snr_db=[12, 31],
                       star_fresh_phase_ms=1., star_fresh_echo=mode == "echo85")
        return cfg

    runner.job_config = job_config


@torch.no_grad()
def cache_iq(packets, device, *, host=False):
    # Cache only deterministic per-packet RMS normalization, never model outputs.
    cache = torch.empty((len(packets), 2, 8192), device="cpu" if host else device, dtype=torch.float32)
    for start in range(0, len(packets), 256):
        idx = slice(start, start + 256)
        cache[idx] = train.sample_iq(packets, idx, "star_b", device)
    return cache


def noise_view(x, generator):
    # Half of the SG examples get a fresh disturbance. Input has unit complex RMS.
    u = torch.rand((len(x), 1, 1), device=x.device, generator=generator)
    scale = torch.where(u < .5, 10 ** (-(30 + 20 * u) / 20), 0.)
    z = x + (scale / 2**.5) * torch.randn(x.shape, device=x.device, generator=generator)
    rms = z.square().sum(1, keepdim=True).mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    return torch.where(u < .5, z / rms, x)


if __name__ == "__main__":
    config = fix.base._read(Path(sys.argv[2]))
    configure(config["run_id"])
    if sys.argv[1] != "dispatch" and config["seed"] != compact.runner.SEED:
        raise ValueError("STAR job seed and run ID disagree")
    compact.runner.main()
