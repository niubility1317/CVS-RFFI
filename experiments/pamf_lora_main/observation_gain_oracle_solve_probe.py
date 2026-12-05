"""Frozen source-U oracle probe for solve strength, iteration count and reference phase."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms
from experiments.pamf_lora_main.observation_gain_source import OracleBatch
from experiments.pamf_lora_main.observation_gain_train import simulate_packet

REF = "20261206-phase1-clean-noise-lora-wisig-s2026120541-r07"
SELECTION = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r03"
STRENGTHS = (.15, .7, 3.)
STEPS = (2, 8)
SCENES = ("practical_low_suburban", "practical_low_urban")
shared = protocol.shared


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] != REF or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the fully scored registered source experiment")
    protocol.verify_weights(root, side, rt, cfg)
    shared.prior.base.numerical_policy()
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != (Path(rt["release_root"]) / "code").resolve():
        raise ValueError("Expected the original registered simulator")
    source, ids, _ = shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    with np.load(project / "runs" / SELECTION / side / "source-selection.npz", allow_pickle=False) as manifest:
        held, fitted, rx = (manifest[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected the disjoint source-U oracle sample")
    packets = protocol.original.packets(source, held, side)
    model = load_observation_restorer(root / side / "noise64" / "model.pt", "cuda")
    modes = ("raw", "noiseless_observation", "aligned_reference", "learned")
    modes += tuple(f"known_noise_action_weight{weight}_cg{steps}" for weight in STRENGTHS for steps in STEPS)
    outcomes = {}
    for scene in SCENES:
        hits = {mode: [] for mode in modes}
        errors = {mode: [] for mode in modes}
        for start in range(0, len(held), shared.MICRO[side]):
            stop = start + shared.MICRO[side]
            samples = [
                simulate_packet(iq, row, receiver, scene, pos % 2 == 1, *shared.NATIVE_RF_HZ[side],
                                cfg["sampling"], split="oracle", oracle=True)
                for pos, (iq, row, receiver) in enumerate(
                    zip(packets[start:stop], held[start:stop], rx[start:stop], strict=True), start)
            ]
            clean, ref, obs, signal, noise, actions = zip(*samples, strict=True)
            to_gpu = lambda x: shared.source_iq_tensor(np.stack(x), "cuda")
            clean, ref, obs, signal, noise = (to_gpu(x) for x in (clean, ref, obs, signal, noise))
            raw, known = obs[:, 0], noise[:, 0]
            guide = reader(clean).argmax(-1)
            waves = [raw, signal, ref, model(raw)]
            oracle = OracleBatch(actions)
            for weight in STRENGTHS:
                for steps in STEPS:
                    model.config["solve_strength"], model.config["cg_steps"] = weight, steps
                    waves.append(model._restore(raw, known_noise=known, known_action=oracle).restored)
            model.config["solve_strength"] = cfg["model"]["solve_strength"]
            model.config["cg_steps"] = cfg["model"]["cg_steps"]
            for mode, wave in zip(modes, waves, strict=True):
                hits[mode].extend((reader(wave).argmax(-1) == guide).tolist())
                errors[mode].extend((rms(wave - ref) / rms(ref)).flatten().tolist())
        flags = {mode: np.asarray(values, dtype=bool) for mode, values in hits.items()}
        outcomes[scene] = {
            mode: dict(matched=int(flag.sum()), relative_reference_rms_p50_p95=np.quantile(errors[mode], [.5, .95]).tolist(),
                       vs_raw=shared.count_delta(flag, flags["raw"]),
                       rx={str(key): dict(n=int((rx == key).sum()), matched=int(flag[rx == key].sum()))
                           for key in np.unique(rx)})
            for mode, flag in flags.items()
        }
    return dict(status="SOURCE_U_PROBE_COMPLETE", side=side, source_role="U_s", packets=len(held),
                weights=REF + "/SIDE/noise64", source_truth_reads=0, target_reads=0, training_updates=0,
                score="agreement_with_original_clean_frozen_prediction", gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                strengths=list(STRENGTHS), cg_steps=list(STEPS), results=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", choices=tuple(shared.WIDTH))
    args = parser.parse_args()
    print(json.dumps(diagnose(args.runtime, args.side), allow_nan=False))
