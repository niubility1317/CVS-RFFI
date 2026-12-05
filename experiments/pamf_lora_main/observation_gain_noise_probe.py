
"""Separate additive noise direction and dose under the same frozen two-stage solver."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms
from experiments.pamf_lora_main.shared_iq_restorer import power
from experiments.pamf_lora_main.observation_gain_train import simulate_packet


RUN = "20261206-diagnostic-noise-direction-dose-lora-wisig-s2026120541-r08"
REF_FIT = "20261206-phase1-clean-noise-lora-wisig-s2026120541-r07"
PAIR_SELECTION = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r03"
MODES = ("raw", "learned", "known_direction", "known_dose", "known_noise")
shared = protocol.shared


def matched_noise(estimated, known, mode):
    known_rms, estimated_rms = power(known).sqrt(), power(estimated).sqrt()
    if mode == "known_direction":
        return known * (estimated_rms / torch.where(known_rms > 0, known_rms, 1.))
    if mode == "known_dose":
        return estimated * (known_rms / torch.where(estimated_rms > 0, estimated_rms, 1.))
    raise ValueError(f"Unexpected matched-noise readout {mode}")


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] != REF_FIT:
        raise ValueError("Expected the frozen Clean-noise candidate experiment")
    protocol.verify_weights(root, side, rt, cfg)
    shared.prior.base.numerical_policy()
    code_root = Path(rt["release_root"]) / "code"
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != code_root.resolve():
        raise ValueError("The source replay requires the released simulator")
    source, ids, _ = shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    panel = project / "runs" / PAIR_SELECTION / side / "source-selection.npz"
    with np.load(panel, allow_pickle=False) as selector:
        held, fitted, rx = (selector[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected the original source-U mechanism holdout")
    models = {arm: load_observation_restorer(root / side / arm / "model.pt", "cuda")
              for arm in protocol.TRIALS[REF_FIT]}
    raw = protocol.original.packets(source, held, side)
    result = {}
    for scene in ("practical_low_suburban", "practical_low_urban"):
        hits = {arm: [] for arm in models}
        edit_levels = {arm: [] for arm in models}
        undefined = {arm: 0 for arm in models}
        for i in range(0, len(raw), shared.MICRO[side]):
            stop = i + shared.MICRO[side]
            draws = [
                simulate_packet(iq, row, receiver, scene, pos % 2 == 1, *shared.NATIVE_RF_HZ[side],
                                cfg["sampling"], split="oracle")
                for pos, (iq, row, receiver) in enumerate(zip(raw[i:stop], held[i:stop], rx[i:stop], strict=True), i)
            ]
            clean_np, _, observed_np, _, noise_np = (np.stack(x) for x in zip(*draws, strict=True))
            clean, obs, known = (shared.source_iq_tensor(x, "cuda") for x in
                                 (clean_np, observed_np[:, 0], noise_np[:, 0]))
            clean_decision = reader(clean).argmax(-1)
            normalized = known / rms(obs)
            for arm, model in models.items():
                original_noise = model.stage.noise
                learned = model._restore(obs)
                waves = [obs, learned.restored]
                undefined[arm] += sum(int((power(stage.noise) == 0).sum()) for stage in learned.stages)
                for mode in MODES[2:4]:
                    frozen_stage_noise = iter(stage.noise / rms(obs) for stage in learned.stages)

                    def intervention(*args):
                        direction, _ = original_noise(*args)
                        return direction, matched_noise(next(frozen_stage_noise), normalized, mode)

                    with patch.object(model.stage, "noise", intervention):
                        waves.append(model(obs))
                waves.append(model._restore(obs, known_noise=known).restored)
                hits[arm].append(np.asarray([(reader(wave).argmax(-1) == clean_decision).tolist() for wave in waves]))
                ratios = [rms(stage.noise) / rms(known) for stage in learned.stages]
                cosines = [(stage.noise.conj() * known).real.mean(-1, keepdim=True) / (rms(stage.noise) * rms(known))
                           for stage in learned.stages]
                edit_levels[arm].append(np.asarray(torch.stack([torch.cat((a, b), 1)
                                                               for a, b in zip(ratios, cosines, strict=True)]).tolist()))
        result[scene] = {}
        for arm in models:
            observed = np.concatenate(hits[arm], axis=1)
            delta = {mode: shared.count_delta(values, observed[1]) for mode, values in zip(MODES, observed, strict=True)}
            stages = np.concatenate(edit_levels[arm], axis=1)
            result[scene][arm] = dict(matched=dict(zip(MODES, observed.sum(1).tolist(), strict=True)),
                                      paired_vs_learned=delta, undefined_learned_directions=undefined[arm],
                                      stage_p50_p95=np.quantile(stages, [.5, .95], axis=1).tolist())
    return dict(status="SOURCE_U_PROBE_COMPLETE", packets=len(held), side=side, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                source_role="U_s", source_truth_reads=0, target_reads=0, training_updates=0,
                source_weights=REF_FIT, columns=["dose_ratio_to_truth", "direction_cosine_to_truth"], results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", choices=tuple(shared.WIDTH))
    args = parser.parse_args()
    print(json.dumps(diagnose(args.runtime, args.side), allow_nan=False))
