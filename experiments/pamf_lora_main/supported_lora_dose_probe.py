"""LoRa exact same-dose source counterfactuals on the prior frozen measurement path."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .factorized_iq_restore import carrier_frame, power, real_dot, spectrum, unframe
from .factorized_iq_study import load_candidates


SCENES = ("practical_low_suburban", "practical_low_urban")
MODES = ("official_gain", "received", "trained_readout", "matched_learned", "matched_weak_preserved",
         "matched_inphase", "matched_inphase_weak", "matched_true_noise", "matched_reverse_noise",
         "exact_noise_removed")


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
    print("DOSE_PROBE_NO_TARGET_CHECKPOINT_PASS", flush=True)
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
                fy, fs, fn, fe = (spectrum(p, rotation) for p in (y, s, truth, learned))
                level = fn.abs().square().median(-1, keepdim=True).values.clamp_min(1e-10) / .69314718
                ratio = fs.abs().square() / level
                weak = (ratio >= .25) & (ratio <= 4.)
                taper = 1. - .75 * weak.to(y.real.dtype)
                direction = fy / fy.abs().clamp_min(1e-8)
                radial = (fe * direction.conj()).real * direction
                edits = (learned, unframe(fe * taper, rotation), unframe(radial, rotation),
                         unframe(radial * taper, rotation), truth, -truth)
                sizes = torch.cat([power(e).sqrt() for e in edits], -1)
                observed = power(y).sqrt()
                valid = sizes.amin(-1, keepdim=True) > .001 * observed
                dose = torch.minimum(sizes[:, :1], .8 * sizes[:, 4:5]) * valid
                proposals = [e * dose / z.clamp_min(1e-8) for e, z in zip(edits, sizes.split(1, -1), strict=True)]
                outs = (strong(y)[2], y, trained, *(y + d for d in proposals), s)
                decisions = torch.cat([reader(b).argmax(-1).unsqueeze(0) for b in outs], 0)
                guesses.append(np.asarray(decisions.tolist(), dtype=np.int16))
                diffs = torch.cat([(power(d).sqrt() - dose).abs() for d in proposals], -1).amax(-1, keepdim=True)
                cosine = torch.cat([real_dot(d, truth) / (power(d) * power(truth)).clamp_min(1e-16).sqrt()
                                    for d in proposals], -1)
                values.append(np.asarray(torch.cat((dose / observed, valid.to(y.real.dtype), diffs / observed,
                                                    cosine), -1).tolist()))
            scores.append(np.concatenate(guesses, -1))
            diagnostics.append(np.concatenate(values, 0))
            print("DOSE_PROBE_PREDICTED", k, scene, len(ids), flush=True)
        bench.save_npz(out / f"panel{k}.npz", ids=ids, rx=rx, day=day, scenes=SCENES, modes=MODES,
                       predictions=np.stack(scores), diagnostics=np.stack(diagnostics))
        print("DOSE_PROBE_FROZEN", k, len(ids), flush=True)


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
                or r["diagnostics"].shape != (2, len(ids), 9)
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
                             versus_matched_learned=pair_summary(hits[:, k], hits[:, 3], coverage, rx))
    bench.write_json(out / "dose-probe-score.json", dict(metrics=metrics, scenes=SCENES,
                     predicted_matched_count=int(coverage.sum()), candidate_count=int(coverage.size),
                     mean_dose=float(stat[..., 0].mean()), max_rms_mismatch=float(stat[..., 2].max()),
                     mean_direction_cosine=[float(np.median(stat[..., i][coverage])) for i in range(3, 9)]))
    print("DOSE_PROBE_TRUTH_LAST_COMPLETE", flush=True)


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
