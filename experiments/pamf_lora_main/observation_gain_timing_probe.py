"""Source-only timing intervention with a frozen estimated receive channel."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms
from experiments.pamf_lora_main.observation_gain_train import simulate_packet
from experiments.pamf_lora_main.shared_iq_restorer import periodic_innovation


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    if rt["run_id"] != protocol.FIR_RUN or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen FIR-range experiment")
    protocol.verify_weights(root, side, rt, cfg)
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the registered source simulator")
    shared = protocol.shared
    shared.prior.base.numerical_policy()
    source, ids, _ = shared.source_access(rt, project, side)
    with np.load(project / "runs" / protocol.FIT_REF / side / "source-selection.npz", allow_pickle=False) as selected:
        held, fitted, receivers = (selected[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected disjoint source-U packets")
    paths = {name: root / side / name / "model.pt" for name in ("fir36", "fir72")}
    paths["parent"] = project / "runs" / protocol.PHASE_RUN / side / "phase05" / "model.pt"
    models = {name: load_observation_restorer(path, "cuda") for name, path in paths.items()}
    packets = protocol.original.packets(source, held, side)
    rows = {name: {"correct": [], "actual_error": [], "true_timing_error": []} for name in models}
    origins = []
    for start in range(0, len(held), shared.MICRO[side]):
        stop = start + shared.MICRO[side]
        draws = [simulate_packet(packet, row, rx, "practical_low_urban", pos % 2 == 1,
                                 *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="oracle")
                 for pos, (packet, row, rx) in enumerate(
                     zip(packets[start:stop], held[start:stop], receivers[start:stop], strict=True), start)]
        _, reference, observed, signal, _ = (np.stack(x) for x in zip(*draws, strict=True))
        convert = lambda x: shared.source_iq_tensor(x, "cuda")
        ref, wave, target = (convert(x) for x in (reference, observed[:, 0], signal))
        causal = torch.arange(start, start + len(reference), device=wave.device).remainder(2).bool()
        origins.extend(causal.cpu().tolist())
        for name, model in models.items():
            scale = rms(wave)
            received = wave / scale
            timing = model.timing(received)
            anchor = timing.advance(received)
            coarse = anchor + model.config["coarse_limit"] * model.coarse(anchor)
            action = model.receive_action(anchor, coarse, timing, periodic_innovation(received))
            exact_timing = timing._replace(gate=causal.to(wave.real.dtype)[:, None])
            predictions = (action.apply(ref / scale) * scale,
                           action._replace(timing=exact_timing).apply(ref / scale) * scale)
            rows[name]["correct"].extend((timing.gate[:, 0].bool() == causal).cpu().tolist())
            for key, estimate in zip(("actual_error", "true_timing_error"), predictions, strict=True):
                error = ((estimate - target).abs().square().sum(-1) /
                         target.abs().square().sum(-1).clamp_min(1e-12)).sqrt()
                rows[name][key].extend(error.cpu().tolist())
    origins = np.asarray(origins)
    result = {}
    for name, values in rows.items():
        result[name] = {}
        for origin, mask in (("aligned", ~origins), ("causal", origins), ("all", np.ones(len(held), dtype=bool))):
            result[name][origin] = {"n": int(mask.sum()), "timing_correct": int(np.asarray(values["correct"])[mask].sum()),
                **{key + "_p50_p95": np.quantile(np.asarray(values[key])[mask], [.5, .95]).tolist()
                   for key in ("actual_error", "true_timing_error")}}
    return dict(status="SOURCE_U_TIMING_COMPLETE", side=side, packets=len(held),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), source_truth_reads=0,
                target_reads=0, training_updates=0, results=result)


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
