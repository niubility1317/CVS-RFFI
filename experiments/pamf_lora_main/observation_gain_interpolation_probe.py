"""Describe continuous-timing fractions and interior interpolation attenuation on source V."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] != protocol.CONTINUOUS_RUN or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected frozen continuous-timing source predictions")
    protocol.verify_weights(root, side, rt, cfg)
    shared = protocol.shared
    shared.prior.base.numerical_policy()
    ids, rx, day, *_ = protocol.frozen(rt, project, root, cfg, side)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    selected = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[selected], ids):
        raise ValueError("Expected the frozen source-V ordering")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    indices = tensor(selected.astype(np.int64, copy=False), "cpu")
    models = {name: load_observation_restorer(root / side / name / "model.pt", "cuda")
              for name in ("soft1", "soft3")}
    results = {}
    for scene in protocol.original.VIEWS:
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        wave = frame.received[indices].to("cuda")
        measures = {name: {"delay": [], "fraction": [], "spectral_retention": []} for name in models}
        for batch in wave.split(shared.prior.stage.BATCH[side]):
            observed = batch / rms(batch)
            spectrum = torch.fft.fft(observed, dim=-1).abs().square()
            frequency = torch.fft.fftfreq(observed.shape[-1], device=observed.device)
            sin2 = (torch.pi * frequency).sin().square()[None, :]
            for name, model in models.items():
                timing = model.timing(observed)
                delay = timing.gate[:, 0] * timing.lag
                fraction = delay - delay.floor()
                response = 1. - 4. * fraction[:, None] * (1. - fraction[:, None]) * sin2
                retention = (spectrum * response).sum(-1) / spectrum.sum(-1).clamp_min(1e-12)
                for key, values in (("delay", delay), ("fraction", fraction), ("spectral_retention", retention)):
                    measures[name][key].extend(values.cpu().tolist())
        results[scene] = {}
        for name, values in measures.items():
            results[scene][name] = {"n": len(values["delay"]),
                "delay_p05_p50_p95": np.quantile(values["delay"], [.05, .5, .95]).tolist(),
                "fraction_p05_p50_p95": np.quantile(values["fraction"], [.05, .5, .95]).tolist(),
                "retention_p05_p50_p95": np.quantile(values["spectral_retention"], [.05, .5, .95]).tolist(),
                "fraction_between_0_2_and_0_8": int(((np.asarray(values["fraction"]) > .2) &
                                                      (np.asarray(values["fraction"]) < .8)).sum())}
    return dict(status="SOURCE_V_INTERPOLATION_COMPLETE", side=side, packets=len(ids),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), source_truth_reads=0, target_reads=0,
                training_updates=0, results=results)


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
