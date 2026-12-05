"""Compare frozen phase estimates with simulated source-U receive signals."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer
from experiments.pamf_lora_main.observation_gain_train import (
    phase_cycles_from_rotation, simulate_packet, source_phase_cycles,
)

CONTEXT_RUN = "20261206-phase1-phase-context-lora-wisig-s2026120541-r16"


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] not in (protocol.PHASE_RUN, CONTEXT_RUN) or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected independently scored, frozen phase-ablation weights")
    protocol.verify_weights(root, side, rt, cfg)
    shared = protocol.shared
    shared.prior.base.numerical_policy()
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the registered source simulator")
    source, ids, _ = shared.source_access(rt, project, side)
    selection = project / "runs" / protocol.FIT_REF / side / "source-selection.npz"
    with np.load(selection, allow_pickle=False) as frozen:
        held, fitted, rx = (frozen[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected disjoint source-U packets")
    names = ("phase0", "phase05") if rt["run_id"] == protocol.PHASE_RUN else ("context05", "context40")
    parent_run, parent_arm = ((protocol.NOISE_RUN, "noise64") if rt["run_id"] == protocol.PHASE_RUN
                              else (protocol.PHASE_RUN, "phase05"))
    paths = {name: root / side / name / "model.pt" for name in names}
    paths["parent"] = project / "runs" / parent_run / side / parent_arm / "model.pt"
    models = {name: load_observation_restorer(path, "cuda") for name, path in paths.items()}
    packets = protocol.original.packets(source, held, side)
    summary = {}
    for scene in ("practical_low_suburban", "practical_low_urban"):
        rows = {name: {"frequency": [], "action_error": []} for name in models}
        frequencies = []
        for start in range(0, len(held), shared.MICRO[side]):
            stop = start + shared.MICRO[side]
            draws = [simulate_packet(packet, row, receiver, scene, pos % 2 == 1,
                                     *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="oracle")
                     for pos, (packet, row, receiver) in enumerate(
                         zip(packets[start:stop], held[start:stop], rx[start:stop], strict=True), start)]
            _, reference, observed, signal, _ = (np.stack(x) for x in zip(*draws, strict=True))
            convert = lambda x: shared.source_iq_tensor(x, "cuda")
            ref, received, clean_signal = (convert(x) for x in (reference, observed[:, 0], signal))
            causal = torch.arange(start, start + len(reference), device=ref.device).remainder(2).bool()
            target = source_phase_cycles(ref, clean_signal, causal, 64.)
            frequencies.extend(target.cpu().tolist())
            for name, model in models.items():
                result = model._restore(received, reference=ref)
                frequency = phase_cycles_from_rotation(result.phase_rotation)
                err = ((result.signal_prediction - clean_signal).abs().square().sum(-1) /
                       clean_signal.abs().square().sum(-1).clamp_min(1e-12)).sqrt()
                rows[name]["frequency"].extend(frequency.cpu().tolist())
                rows[name]["action_error"].extend(err.cpu().tolist())
        target = np.asarray(frequencies)
        summary[scene] = {"target_abs_p50_p95": np.quantile(abs(target), [.5, .95]).tolist(),
                          "target_outside_8": int((abs(target) > 8.).sum()), "models": {}}
        for name, values in rows.items():
            predicted = np.asarray(values["frequency"])
            summary[scene]["models"][name] = {
                "abs_frequency_error_p50_p95": np.quantile(abs(predicted - target), [.5, .95]).tolist(),
                "action_error_p50_p95": np.quantile(values["action_error"], [.5, .95]).tolist(),
            }
    return dict(status="SOURCE_U_PROBE_COMPLETE", side=side, packets=len(held),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), source_truth_reads=0, target_reads=0,
                training_updates=0, results=summary)


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
