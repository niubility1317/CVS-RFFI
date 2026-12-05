"""Source-U diagnostic of local spectral noise direction and same-weight shutoff."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms
from experiments.pamf_lora_main.observation_gain_train import restoration_target, simulate_packet


@torch.no_grad()
def diagnose(runtime, side, action_run=False):
    rt, project, root, cfg = protocol.spec(runtime)
    expected_run = protocol.ACTION_FIDELITY_RUN if action_run else protocol.STFT_DIRECTION_RUN
    if rt["run_id"] != expected_run or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen local-spectral source screen")
    protocol.verify_weights(root, side, rt, cfg)
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the registered source simulator")
    shared = protocol.shared
    shared.prior.base.numerical_policy()
    source, ids, _ = shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    with np.load(project / "runs" / protocol.FIT_REF / side / "source-selection.npz", allow_pickle=False) as selection:
        held, fitted, receivers = (selection[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected disjoint source-U packets")
    packets = protocol.original.packets(source, held, side)
    names = ("action09", "action30") if action_run else ("stft16_64", "stft32_128")
    paths = {name: root / side / name / "model.pt" for name in names}
    parent_run, parent_name = ((protocol.STFT_DIRECTION_RUN, "stft32_128") if action_run else
                               (protocol.RELATIVE_NOISE_RUN, "rel025"))
    paths["parent"] = project / "runs" / parent_run / side / parent_name / "model.pt"
    models = {name: load_observation_restorer(path, "cuda") for name, path in paths.items()}
    result = {}
    for scene in ("practical_low_suburban", "practical_low_urban"):
        flags = {name: {mode: [] for mode in ("raw", "learned", "local_off", "known_noise", "known_timing")} for name in models}
        errors = {name: {mode: [] for mode in ("learned", "local_off")} for name in models}
        transports = {name: {mode: [] for mode in ("learned", "local_off")} for name in models}
        wave_deltas = {name: [] for name in models}
        state_errors = {name: {mode: [] for mode in ("learned", "known_noise", "known_timing")} for name in models}
        timing_gates = {name: [] for name in models}
        causal_rows = []
        for start in range(0, len(held), shared.MICRO[side]):
            stop = start + shared.MICRO[side]
            samples = [simulate_packet(packet, row, rx, scene, pos % 2 == 1,
                                       *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="oracle")
                       for pos, (packet, row, rx) in enumerate(
                           zip(packets[start:stop], held[start:stop], receivers[start:stop], strict=True), start)]
            clean, aligned, observed, signal, noise = zip(*samples, strict=True)
            convert = lambda values: shared.source_iq_tensor(np.stack(values), "cuda")
            clean, aligned, observed, signal, noise = (convert(values) for values in (clean, aligned, observed, signal, noise))
            raw, true_noise = observed[:, 0], noise[:, 0]
            causal = torch.tensor([pos % 2 == 1 for pos in range(start, min(stop, len(held)))], device=raw.device)
            causal_rows.extend(causal.cpu().tolist())
            output_reference = restoration_target(aligned, causal, observation_frame=True)
            reference = reader(clean).argmax(-1)
            for name, model in models.items():
                captured_timing = []
                hook = model.timing.register_forward_hook(lambda module, args, output: captured_timing.append(output))
                try:
                    actual = model._restore(raw, transport=True, capture=True, reference=aligned)
                finally:
                    hook.remove()
                timing_gates[name].extend(captured_timing[0].gate[:, 0].cpu().tolist())
                local = model.stage.spectral_direction
                model.stage.spectral_direction = None
                try:
                    local_off = model._restore(raw, transport=True)
                finally:
                    model.stage.spectral_direction = local
                known_noise = model._restore(raw, known_noise=true_noise, capture=True, reference=aligned)
                def override_timing(module, args, output):
                    return output._replace(gate=causal.to(output.gate.dtype)[:, None])
                timing_override = model.timing.register_forward_hook(override_timing)
                try:
                    known_timing = model._restore(raw, capture=True, reference=aligned)
                finally:
                    timing_override.remove()
                for mode, output in (("learned", actual), ("known_noise", known_noise), ("known_timing", known_timing)):
                    waves = (output.coarse, output.stages[0].trajectory[1], output.stages[0].trajectory[2],
                             output.stages[1].trajectory[1], output.stages[1].trajectory[2])
                    ratios = [rms(wave - aligned) / rms(aligned) for wave in waves]
                    ratios += [rms(output.signal_prediction - signal) / rms(signal),
                               rms(output.restored - output_reference) / rms(output_reference)]
                    state_errors[name][mode].extend(torch.cat(ratios, dim=-1).cpu().tolist())
                delta_rms = (actual.restored - local_off.restored).abs().square().mean(-1, keepdim=True).sqrt()
                wave_deltas[name].extend((delta_rms / rms(raw))[:, 0].cpu().tolist())
                for mode, wave in zip(flags[name], (raw, actual.restored, local_off.restored,
                                                    known_noise.restored, known_timing.restored), strict=True):
                    flags[name][mode].extend((reader(wave).argmax(-1) == reference).cpu().tolist())
                shape = (raw.shape[0], 8, raw.shape[-1] // 8)
                spectrum = torch.fft.fftshift(torch.fft.fft(true_noise, norm="ortho"), dim=-1).reshape(shape)
                for mode, output in (("learned", actual), ("local_off", local_off)):
                    transports[name][mode].extend(torch.stack([stage.transport for stage in output.stages], dim=1).cpu().tolist())
                    residual = torch.fft.fftshift(torch.fft.fft(output.stages[0].noise - true_noise, norm="ortho"), dim=-1).reshape(shape)
                    errors[name][mode].extend((residual.abs().square().mean(-1) /
                                               spectrum.abs().square().mean(-1).clamp_min(1e-12)).cpu().tolist())
        result[scene] = {}
        for name, values in flags.items():
            baseline = np.asarray(values["learned"], dtype=bool)
            strata = {}
            for group, mask in (("no_delay", ~np.asarray(causal_rows)), ("causal_delay", np.asarray(causal_rows)),
                                ("decision_match", baseline), ("decision_mismatch", ~baseline)):
                strata[group] = dict(n=int(mask.sum()), errors={mode: np.median(np.asarray(rows)[mask], axis=0).tolist()
                                                               for mode, rows in state_errors[name].items()} if mask.any() else {},
                                     timing_gate_p50=float(np.median(np.asarray(timing_gates[name])[mask])) if mask.any() else None)
            result[scene][name] = dict(noise_band_relative_mse_p50={mode: np.median(values, axis=0).tolist()
                                                                    for mode, values in errors[name].items()},
                local_on_off_wave_rms_ratio_p05_p50_p95=np.quantile(wave_deltas[name], [.05, .5, .95]).tolist(),
                stage_transport_p50={mode: np.median(values, axis=0).tolist()
                                     for mode, values in transports[name].items()},
                source_relative_state_error_p50={mode: np.median(values, axis=0).tolist()
                                                 for mode, values in state_errors[name].items()},
                source_state_error_strata=strata,
                readouts={mode: dict(matched=int(np.sum(matches)),
                                     vs_learned=shared.count_delta(np.asarray(matches, dtype=bool), baseline))
                          for mode, matches in values.items()})
    return dict(status="SOURCE_U_STFT_PROBE_COMPLETE", side=side, packets=len(held),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), source_truth_reads=0, target_reads=0,
                training_updates=0, proxy="agreement_with_clean_frozen_reader", results=result)


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]), sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == "action"), allow_nan=False))
