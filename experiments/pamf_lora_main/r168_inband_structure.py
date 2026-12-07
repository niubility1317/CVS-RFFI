"""Test in-band repeat directions against complete R168 with the exact action."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .r168_branch_prefix_run import dispatch
from .r168_observation_denoiser import cap_edit
from .r168_shared_source_run import (
    BATCH, SIDES, VIEWS, bind_simulator, classify, evaluation_case, iq, panel, read,
    replay, scoring_reader, source_u, write,
)
from .r168_shared_trainable import energy, solve
from .r168_single_denoise import edit_rms, gated, spectral_bands
from .r168_wiener_denoise import MODES as WIENER_MODES, WienerDenoiser, wiener_edit
from .simulator_joint_restorer import SimulatorAction


SEED = 2026120788
WIENER_RUN = "20261207-diagnostic-r168-wiener-denoise-lora-wisig-s2026120777-r01"
WIENER_COMMIT = "210658dbd7c47ddc5e80661131255f6a0e4712bc"
PROTOCOL = {"lora": (8, 1024, 48), "wisig": (10, 20, 2)}
MODES = ("full_r168", "no_edit", "wiener", "protected_iq", "plain_oracle",
         "protected_oracle", "protected_inverse_oracle")
DIAGNOSTICS = ("observation_nmse", "output_nmse", "additional_edit_rms")


def blocks(wave, side):
    count, width, _ = PROTOCOL[side]
    return wave[:, :count*width].unflatten(-1, (count, width))


def unblocks(frames, like):
    flat = frames.flatten(1)
    return torch.cat((flat, torch.zeros_like(like[:, flat.shape[-1]:])), -1)


def shared_reference(y, side):
    """Predict repeats from neighboring peers with cross-fitted amplitude and phase."""
    count, width, edge = PROTOCOL[side]
    frames = blocks(y, side)
    index = torch.arange(count, device=y.device)
    peer = index[:, None] + index.new_tensor([-2, -1, 1, 2])
    exists = (peer >= 0) & (peer < count)
    candidates = frames[:, peer.clamp(0, count - 1)]
    time = torch.arange(width, device=y.device)
    selected = (time >= edge) & (time < width-edge)
    fold = (time // (width // 4)) % 2 == 0

    def statistics(mask):
        a = frames[:, :, None, mask]
        b = candidates[..., mask]
        overlap = (a * b.conj()).sum(-1)
        a_power, b_power = a.abs().square().sum(-1), b.abs().square().sum(-1)
        rho = overlap / (a_power * b_power).clamp_min(1e-12).sqrt()
        direction = rho / rho.abs().clamp_min(1e-6)
        gain = (a_power / b_power.clamp_min(1e-12)).sqrt().clamp(.70, 1.40)
        return rho, direction, gain

    rho_a, phase_a, gain_a = statistics(selected & fold)
    rho_b, phase_b, gain_b = statistics(selected & ~fold)
    confidence = ((rho_a * phase_b.conj()).real.minimum((rho_b * phase_a.conj()).real)
                  .clamp(0., 1.))
    accepted = exists & (confidence >= .22)
    weight = confidence * accepted
    peer_count = accepted.sum(-1)
    supported = peer_count >= 2
    if side == "lora":
        supported = supported & (index > 0) & (index < count - 1)
    gain = torch.where(fold, (phase_b * gain_b)[..., None], (phase_a * gain_a)[..., None])
    template = (candidates * gain * weight[..., None]).sum(2) / weight.sum(2, keepdim=True).clamp_min(1e-6)
    margin = time.minimum(width - 1 - time)
    taper = (margin / edge).clamp(0., 1.) * supported[..., None]
    confidence = weight.sum(-1) / peer_count.clamp_min(1)
    return unblocks(template, y), unblocks(taper, y.real), confidence * supported


def apply_band_gain(y, gain):
    adjusted = (spectral_bands(y) * gain[..., None]).flatten(1)
    return torch.fft.ifft(torch.fft.ifftshift(adjusted, dim=-1), norm="ortho")


def remove_projection(direction, coherent):
    coefficient = (coherent.conj() * direction).sum(-1, keepdim=True)
    coefficient = coefficient / coherent.abs().square().sum(-1, keepdim=True).clamp_min(1e-9)
    return direction - coefficient * coherent


def directions(y, base, keep, active, side):
    template, taper, confidence = shared_reference(y, side)
    applied_keep = torch.where(active, keep, torch.ones_like(keep))
    template = apply_band_gain(template, applied_keep)
    in_band = keep.square()
    plain = taper * apply_band_gain(taper * (base-template), in_band)
    coherent = taper * apply_band_gain(taper * template, in_band)
    protected = unblocks(remove_projection(blocks(plain, side), blocks(coherent, side)), y)
    return plain, protected, confidence


def fit_referenced_edit(y, candidate, residual, side):
    """Fit bounded complex gains for disjoint blocks, without any TX information."""
    direction, target = blocks(candidate, side), blocks(residual, side)
    gain = (direction.conj() * target).sum(-1, keepdim=True)
    gain = gain / direction.abs().square().sum(-1, keepdim=True).clamp_min(1e-9)
    gain = torch.complex(gain.real.clamp(0., 1.), gain.imag.clamp(-.25, .25))
    return cap_edit(unblocks(direction * gain, y), y, .25)


def base_model(rt, side):
    prior = Path(rt["project"]) / "runs" / WIENER_RUN
    if read(prior/"state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
        raise ValueError("Expected the fixed source-only Wiener experiment")
    fit = read(prior/side/"fit.json")
    if (fit["status"], fit["commit"], fit["source_v_reads"], fit["source_truth_reads"], fit["target_reads"]) != (
            "WEIGHTS_FROZEN", WIENER_COMMIT, 0, 0, 0):
        raise ValueError("Wiener reference has the wrong source contract")
    model = WienerDenoiser().cuda().eval()
    model.load_state_dict(torch.load(prior/side/"model.pt", weights_only=True))
    return model, fit["threshold"]


def candidates(model, threshold, y, side):
    bands, noise, signal = model.estimate(y)
    base, active = gated(y, wiener_edit(bands, noise, signal), threshold)
    keep = signal / (noise + signal).clamp_min(1e-8)
    plain, protected, confidence = directions(y, base, keep, active, side)
    return base, plain, protected, confidence


@torch.no_grad()
def smoke(rt, side):
    packets, _, _ = source_u(rt, side, 1)
    y = iq(packets[:BATCH])
    base, _, protected, _ = candidates(*base_model(rt, side), y, side)
    classify(scoring_reader(rt, side), (base-protected).repeat(len(MODES), 1), side)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, y.shape[-1], flush=True)


@torch.no_grad()
def predict(rt, side):
    root, project = Path(rt["run_root"]), Path(rt["project"])
    model, cut = base_model(rt, side)
    reader = scoring_reader(rt, side)
    ids, rx, day = panel(project, side)
    original, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    decisions, metrics, eligible = [], [], []
    for view in VIEWS:
        labels, detail, support = [], [], []
        for start in range(0, len(ids), BATCH):
            values = [evaluation_case(original[i], view, lambda i=i: render(i, view), side)
                      for i in range(start, min(start+BATCH, len(ids)))]
            _, y, z = (iq(np.stack([row[j] for row in values])) for j in range(3))
            action = SimulatorAction.pack([row[3] for row in values], y.device)
            zero = y.real.new_zeros((len(y), 1))
            base, plain, protected, confidence = candidates(model, cut, y, side)
            iq_dose = .5 * ((confidence-.25)/.60).clamp(0., 1.)[..., None]
            iq_edit = cap_edit(unblocks(blocks(protected, side)*iq_dose, y), y, .25)
            raw_edit = fit_referenced_edit(y, plain, base-z, side)
            safe_edit = fit_referenced_edit(y, protected, base-z, side)
            observations = (z, y, base, base-iq_edit, base-raw_edit, base-safe_edit)
            recovered = tuple(solve(wave, action, zero) for wave in observations)
            half, half_solved = base-.5*safe_edit, solve(base-.5*safe_edit, action, zero)
            choices = (base, half, observations[-1])
            solved_choices = (recovered[2], half_solved, recovered[-1])
            best = torch.cat([energy(x-recovered[0]) for x in solved_choices], -1).argmin(-1)
            rows = torch.arange(len(y), device=y.device)
            observations = (*observations, torch.stack(choices, 1)[rows, best])
            recovered = (*recovered, torch.stack(solved_choices, 1)[rows, best])
            labels.append(classify(reader, torch.cat(recovered), side).reshape(len(MODES), len(y)))
            detail.append(torch.stack([
                torch.cat((energy(wave-z) / energy(z).clamp_min(1e-7),
                           energy(output-recovered[0]) / energy(recovered[0]).clamp_min(1e-7),
                           edit_rms(y, wave-base)), -1)
                for wave, output in zip(observations, recovered, strict=True)
            ]).cpu().numpy())
            support.append((confidence > 0).float().mean(-1).cpu().numpy())
        decisions.append(np.concatenate(labels, axis=1))
        metrics.append(np.concatenate(detail, axis=1))
        eligible.append(np.concatenate(support))
        print("SOURCE_VIEW_FROZEN", side, view, len(ids), flush=True)
    with (root/side/"predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=decisions, metrics=metrics, eligible=eligible)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root, project = Path(rt["run_root"]), Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root/"state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Require both prediction artifacts and a separate CPU scoring process")
    frozen = {}
    for side in SIDES:
        with np.load(root/side/"predictions.npz", allow_pickle=False) as d:
            ids, rx, day, labels, metrics, eligible = (d[k] for k in ("ids","rx","day","decisions","metrics","eligible"))
        shape = (len(VIEWS), len(MODES), len(ids))
        if (labels.shape != shape or metrics.shape != (*shape, len(DIAGNOSTICS))
                or eligible.shape != (len(VIEWS), len(ids))
                or not np.isfinite(metrics).all() or not np.isfinite(eligible).all()
                or not all(np.array_equal(a,b) for a,b in zip((ids,rx,day),panel(project,side),strict=True))):
            raise ValueError("Missing or mismatched frozen source rows")
        with np.load(project/"runs"/WIENER_RUN/side/"predictions.npz", allow_pickle=False) as previous:
            modes = [WIENER_MODES.index(k) for k in ("full_r168","no_edit","learned_both")]
            if (not all(np.array_equal(a,previous[key]) for a,key in zip((ids,rx,day),("ids","rx","day"),strict=True))
                    or not np.array_equal(labels[:, :3], previous["decisions"][:, modes])):
                raise ValueError("Physical row or shared predictions differ from frozen Wiener run")
        frozen[side] = ids, rx, labels, metrics, eligible
    results = {}
    rng = np.random.default_rng(SEED)
    for side, (ids, rx, labels, metrics, eligible) in frozen.items():
        actual = labels == source_truth(project, side, ids, rx)
        strata = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(row,(2000,len(row))) for row in strata], axis=1)

        def summarize(rows):
            hits, stats, decisions = actual[rows], metrics[rows], labels[rows]
            m = {}
            for j,name in enumerate(MODES):
                delta = hits[:,j].astype(np.int8) - hits[:,2]
                ci = np.quantile(100*delta.mean(0)[draws].mean(-1), [.025,.975])
                vals = stats[:,j]
                m[name] = dict(correct=int(hits[:,j].sum()), net=int(delta.sum()),
                               fixed=int((delta>0).sum()), harmed=int((delta<0).sum()),
                               decision_changes=int((decisions[:,j]!=decisions[:,2]).sum()),
                               ci95_pp=ci.tolist(), edited=int((vals[...,-1]>0).sum()),
                               median=dict(zip(DIAGNOSTICS,np.median(vals,axis=(0,1)).tolist())))
            return dict(n=int(hits[:,0].size), modes=m,
                        mean_supported_fraction=float(eligible[rows].mean()))
        cases = {view:summarize([i]) for i,view in enumerate(VIEWS)}
        total = summarize(slice(1,None))
        low = cases["practical_low_urban"]["modes"]
        candidates_ready = []
        for name in ("protected_oracle","protected_inverse_oracle","plain_oracle"):
            if (low[name]["net"] >= 3 and total["modes"][name]["net"] >= 3
                    and max(low[name]["ci95_pp"][0],total["modes"][name]["ci95_pp"][0]) > 0
                    and cases["clean"]["modes"][name]["harmed"] == 0
                    and all(cases[k]["modes"][name]["net"] >= -2 for k in VIEWS[1:] if k != "practical_low_urban")):
                candidates_ready.append(name)
        results[side] = dict(cases=cases, practical=total, candidates_ready=candidates_ready)
    write(root/"scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=results))
    print("STRUCTURE_TRUTH_LAST_COMPLETE", len(SIDES), len(VIEWS), len(MODES), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dispatch","smoke","predict","score"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", nargs="?", choices=SIDES)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.stage == "dispatch":
        dispatch(args.runtime, rt, pre_prediction_stage="smoke")
    elif args.stage == "score":
        score(rt)
    else:
        bind_simulator(rt)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        {"smoke":smoke,"predict":predict}[args.stage](rt, args.side)


if __name__ == "__main__":
    main()
