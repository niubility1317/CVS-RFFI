"""LoRa oracle direction substitution within matched spectral quartiles."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .factorized_iq_restore import blocks, carrier_frame, power, spectrum, unframe
from .factorized_iq_study import load_candidates


SCENES = ("practical_low_suburban", "practical_low_urban")
MODES = ("official_gain", "received", "matched_learned", "oracle_all", "oracle_lowest",
         "oracle_lower_middle", "oracle_upper_middle", "oracle_highest",
         "oracle_phase", "oracle_amplitude", "exact_noise_removed")


@torch.no_grad()
def predict(project, out, original_panels, weights):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import evidence_conditioned_study as io
    from . import observation_gain_exact_source_v_probe as trace
    from . import packet_dose_ladder as ladder
    from . import parallel_iq_direction as original

    strong = original.Fork(project, "lora")
    reader = identity.reader(project, "lora")
    model = load_candidates(weights, "lora", 2026121281, "phase")[-1]
    strong.smoke(torch.randn(2, 8192, device="cuda:0", dtype=torch.complex64))
    print("BAND_PROBE_NO_TARGET_CHECKPOINT_PASS", flush=True)
    for k in (0, 1):
        root = original_panels / f"panel{k}"
        ids, rx, day = ladder.selection(root, "lora", k)
        _, replay = trace.replay_inputs(project, "lora", ids, rx, day)
        scores, diagnostics = [], []
        for scene in SCENES:
            packet = bench.load_npz(root / f"{scene}.npz")
            if not np.array_equal(packet["ids"], ids):
                raise ValueError("Source packet order changed")
            paired = [replay(i, scene) for i in range(len(ids))]
            actual, signal = (np.asarray(z, np.complex64) for z in zip(*paired, strict=True))
            ref = packet["raw"]
            if not np.array_equal(actual, ref):
                raise ValueError("Exact noise directions must reproduce the frozen source observation")
            guesses, values = [], []
            for j in range(0, len(ids), 12):
                y = io.arr_tensor(ref[j:j + 12], "cuda:0")
                s = io.arr_tensor(signal[j:j + 12], "cuda:0")
                q = model(y, details=True)
                trained = q.measured * q.scale
                learned = trained - y
                truth = s - y
                rotation = carrier_frame(y)
                fs, actual, est = (spectrum(p, rotation) for p in (s, truth, learned))
                en = power(est).clamp_min(1e-12).sqrt()
                an = power(actual).clamp_min(1e-12).sqrt()
                live = (en > 1e-5) & (an > 1e-5)
                dose = torch.minimum(en, .8 * an) * live
                matched = est * dose / en
                exact = actual * dose / an
                p_s = fs.abs().square()
                # The exact noiseless observed power is an oracle sorting key only.
                ordering = p_s.argsort(dim=-1).unflatten(-1, (4, p_s.shape[-1] // 4))
                parts, edit_share, signal_share = [], [], []
                for m in ordering.unbind(-2):
                    mask = torch.zeros_like(p_s, dtype=torch.bool).scatter(-1, m, True)
                    h = matched * mask
                    q = actual * mask
                    e0 = power(h).sqrt()
                    e1 = power(q).clamp_min(1e-12).sqrt()
                    replace = torch.where(e1 > 1e-5, q * e0 / e1, h)
                    parts.append(matched * (~mask) + replace)
                    edit_share.append((h.abs().square().sum((-1, -2)) /
                                       matched.abs().square().sum((-1, -2)).clamp_min(1e-8))[:, None])
                    signal_share.append(((p_s * mask).sum((-1, -2)) /
                                         p_s.sum((-1, -2)).clamp_min(1e-8))[:, None])
                phase_only = torch.polar(matched.abs(), actual.angle())
                true_amp = actual.abs() * dose / an
                amplitudes = torch.polar(true_amp, matched.angle())
                tested = [matched, exact, *parts, phase_only, amplitudes]
                deltas = [unframe(t, rotation) for t in tested]
                outputs = [strong(y)[2], y, *(y + v for v in deltas), s]
                logits = [reader(v) for v in outputs]
                if any(t.shape != (len(y), identity.CLASSES_PER_SIDE["lora"])
                       or not bool(t.isfinite().all()) for t in logits):
                    raise ValueError("Nonfinite frozen classifier output")
                guesses.append(np.asarray(torch.stack([v.argmax(-1) for v in logits]).tolist(), dtype=np.int16))
                scale = power(y).clamp_min(1e-8).sqrt()
                mismatch = torch.stack([(power(blocks(q)).sqrt() - dose).abs().amax(1)
                                        for q in deltas]).amax(0) / scale
                dose_average = power(deltas[0]).sqrt() / scale
                valid = (live.all(1) & (mismatch < 1e-5)).to(y.real.dtype)
                if not bool((mismatch < 1e-5).all()):
                    raise ValueError("Spectral swap changed the matched per-window edit RMS")
                values.append(np.asarray(torch.cat((dose_average, valid, mismatch, *edit_share, *signal_share), -1).tolist()))
            scores.append(np.concatenate(guesses, -1))
            diagnostics.append(np.concatenate(values, 0))
            print("BAND_PROBE_PREDICTED", k, scene, len(ids), flush=True)
        bench.save_npz(out / f"panel{k}.npz", ids=ids, rx=rx, day=day, scenes=SCENES, modes=MODES,
                       predictions=np.stack(scores), diagnostics=np.stack(diagnostics))
        print("BAND_PROBE_FROZEN", k, len(ids), flush=True)


def score(project, out, original_panels):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import packet_dose_ladder as ladder
    from .packet_iq_policy import pair_summary

    matrices = []
    for k in (0, 1):
        r = bench.load_npz(out / f"panel{k}.npz")
        ids, rx, day = ladder.selection(original_panels / f"panel{k}", "lora", k)
        if (tuple(r["scenes"]) != SCENES or tuple(r["modes"]) != MODES
                or r["predictions"].shape != (2, len(MODES), len(ids))
                or r["diagnostics"].shape != (2, len(ids), 11)
                or not np.isfinite(r["diagnostics"]).all()
                or any(not np.array_equal(r[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Incomplete frozen counterfactual predictions")
        matrices.append((ids, rx, r["predictions"], r["diagnostics"]))
    if np.intersect1d(matrices[0][0], matrices[1][0]).size:
        raise ValueError("Overlapping source packets")
    hits = np.concatenate([p == identity.source_truth(project, "lora", ids, rx)[None, None]
                           for ids, rx, p, _ in matrices], -1)
    stat = np.concatenate([d for _, _, _, d in matrices], 1)
    rx = np.concatenate([g for _, g, _, _ in matrices])
    coverage = stat[..., 1] == 1
    metrics = {}
    for k, mode in enumerate(MODES):
        metrics[mode] = dict(correct=hits[:, k].sum(-1).tolist(),
                             versus_native_gain=pair_summary(hits[:, k], hits[:, 0],
                                                            np.ones_like(coverage), rx),
                             versus_matched_learned=pair_summary(hits[:, k], hits[:, 2], coverage, rx))
    bench.write_json(out / "band-probe-score.json", dict(metrics=metrics, scenes=SCENES,
                     predicted_matched_count=int(coverage.sum()), candidate_count=int(coverage.size),
                     mean_dose=float(stat[..., 0].mean()), max_rms_mismatch=float(stat[..., 2].max()),
                     mean_corrected_energy_share=[float(stat[..., i][coverage].mean()) for i in range(3, 7)],
                     mean_signal_energy_share=[float(stat[..., i][coverage].mean()) for i in range(7, 11)]))
    print("BAND_PROBE_TRUTH_LAST_COMPLETE", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("predict", "score"))
    arg.add_argument("project", type=Path)
    arg.add_argument("out", type=Path)
    arg.add_argument("panels", type=Path)
    arg.add_argument("--weights", type=Path)
    opt = arg.parse_args()
    if opt.stage == "predict":
        predict(opt.project, opt.out, opt.panels, opt.weights)
    else:
        score(opt.project, opt.out, opt.panels)
