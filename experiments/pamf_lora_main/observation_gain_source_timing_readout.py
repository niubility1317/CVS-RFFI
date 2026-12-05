"""Inspect frozen timing decisions on the existing, truth-blind source-V panel."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms

BOUNDARY_RUN = "20261206-phase1-boundary-augmentation-lora-wisig-s2026120541-r24"


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] not in (protocol.TIMING_RUN, BOUNDARY_RUN) or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen, independently scored timing experiment")
    protocol.verify_weights(root, side, rt, cfg)
    shared = protocol.shared
    shared.prior.base.numerical_policy()
    ids, rx, day, *_ = protocol.frozen(rt, project, root, cfg, side)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    selected = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[selected], ids):
        raise ValueError("Expected the frozen source-V row ordering")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    indices = tensor(selected.astype(np.int64, copy=False), "cpu")
    names = ("timing3", "timing5") if rt["run_id"] == protocol.TIMING_RUN else ("zero50", "zero100")
    paths = {name: root / side / name / "model.pt" for name in names}
    paths["parent"] = project / "runs" / protocol.FIR_RUN / side / "fir36" / "model.pt"
    models = {name: load_observation_restorer(path, "cuda") for name, path in paths.items()}
    result = {}
    for scene in protocol.original.VIEWS:
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        wave = frame.received[indices].to("cuda")
        decisions = {name: [] for name in models}
        for batch in wave.split(shared.prior.stage.BATCH[side]):
            observed = batch / rms(batch)
            for name, model in models.items():
                decisions[name].extend(model.timing(observed).gate[:, 0].bool().cpu().tolist())
        result[scene] = {}
        for name, values in decisions.items():
            flags = np.asarray(values)
            result[scene][name] = {"causal_selected": int(flags.sum()), "n": len(flags),
                "rx": {str(group): {"causal_selected": int(flags[rx == group].sum()), "n": int((rx == group).sum())}
                       for group in np.unique(rx)}}
    return dict(status="SOURCE_V_TIMING_READOUT_COMPLETE", side=side, packets=len(ids),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), source_truth_reads=0, target_reads=0,
                training_updates=0, results=result)


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
