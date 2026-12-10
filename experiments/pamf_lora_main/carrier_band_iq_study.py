"""Train and score local readbacks using fixed same-side source-U noise twins."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .carrier_band_iq_model import (ARMS, BASE_ARMS, COMPLEMENT_ARMS, POLAR_ARMS, CONTEXT, TAIL,
                                    CarrierBandRestorer, power, training_loss)
from .source_pair_consistency_model import one_loss
from .factorized_iq_restore import blocks, carrier_frame
from .factorized_iq_study import bank as original_bank
from .supported_iq_model import solve


PAIR_RUN = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
PROBE_RUN = "20261206-phase1-shared-operator-probes-lora-wisig-s2026120541-r105"
PROBE_KEYS = ("action_probe", "probe_forward_target", "probe_adjoint_target")
MODEL_SEED = 2026121329
NATIVE = {"wisig": (256, 24), "lora": (8192, 0)}
def modes(arms):
    labels = ("strong", "raw", *arms, *(f"{name}_measured" for name in arms),
              *(f"{name}_before_band" for name in arms))
    if arms == POLAR_ARMS:
        return (*labels, "polar_phase_only", "polar_radial_only")
    return labels


def polar_readouts(y, state, model):
    q = y / state.raw.scale
    damage = state.raw.activity
    proposal = (q - state.raw.before_direction) / damage.clamp_min(1e-12)
    frame = carrier_frame(q)
    measurement = model.restorer.refine_measurement
    joint = q - damage * measurement(q, proposal, frame, component="joint")
    torch.testing.assert_close(joint, state.measured, rtol=2e-4, atol=8e-6)
    outputs = [q - damage * measurement(q, proposal, frame, component=part) for part in ("phase", "radial")]
    for result in outputs:
        torch.testing.assert_close(power(blocks(q - result)), power(blocks(q - state.raw.before_direction)),
                                   rtol=2e-4, atol=2e-6)
    return [result * state.raw.scale for result in outputs]


def model_for(arm, side):
    return CarrierBandRestorer(arm, NATIVE[side][1])


def bank(project, side):
    data, use, held = original_bank(project, side)
    source = project / "runs" / PROBE_RUN
    state = json.loads((source / "state.json").read_text("utf-8"))
    if (state["status"], state["target_reads"]) != ("SOURCE_SCORED", 0):
        raise ValueError("Expected original same-side exact operator probes")
    proof = json.loads((source / side / "probe-prepare.json").read_text("utf-8"))
    expected = dict(status="READY", source_role="U_s", exact_waveform_replay=True,
                    count=len(data["clean"]), seed=2026120713, source_pool=PAIR_RUN, target_reads=0)
    if proof != expected:
        raise ValueError("Operator targets must be exact replays of the same ordered source IQ")
    probes = torch.load(str(source / side / "operator-probes.pt"), map_location="cpu",
                        mmap=True, weights_only=True)
    if set(probes) != set(PROBE_KEYS) or any(v.shape != data["clean"].shape for v in probes.values()):
        raise ValueError("Probe cache must match the same-side frozen IQ grid")
    return dict(data, **probes), use, held


def batch_data(data, ix, draw, active, device, ends):
    clean = data["clean"][ix]
    y = torch.where(active[:, None], data["observed"][ix, draw], clean)
    second = torch.where(active[:, None], data["observed"][ix, 1 - draw], clean)
    signal = torch.where(active[:, None], data["signal"][ix], clean)
    reference = torch.where(active[:, None], data["reference"][ix], clean)
    probe = tuple(data[key][ix] for key in PROBE_KEYS)
    return (v.to(device) for v in (y, second, clean, reference, signal, active, *probe, ends))


@torch.no_grad()
def validate(model, data, held, batch, device):
    model.eval()
    values = torch.zeros(3, device=device)
    for ix in held.split(batch):
        for view in range(3):
            draw = torch.full_like(ix, min(view, 1))
            active = torch.full((len(ix),), view != 2, dtype=torch.bool)
            ends = CONTEXT + (ix * 43).remainder(data["clean"].shape[-1] - TAIL - CONTEXT)
            y, _, clean, ref, signal, flags, probe, forward, adjoint, dur = batch_data(
                data, ix, draw, active, device, ends)
            loss = one_loss(model, model(y, details=True), y, clean, ref, signal, flags,
                            (probe, forward, adjoint), dur)
            values[view] += loss * len(ix)
    return (values / len(held)).tolist()


def fit(project, side, out, arm, seed, steps, batch):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda:0"
    data, use, held = bank(project, side)
    model = model_for(arm, side).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    sampler = torch.Generator().manual_seed(seed + 311)
    best = float("inf")
    params = sum(p.numel() for p in model.parameters())
    print("CARRIER_RANDOM_INIT", side, arm, seed, params, flush=True)
    for step in range(1, steps + 1):
        model.train()
        index = use[torch.randint(len(use), (batch,), generator=sampler)]
        draw = torch.randint(2, (batch,), generator=sampler)
        active = torch.rand(batch, generator=sampler) > .27
        ends = torch.randint(CONTEXT, data["clean"].shape[-1] - TAIL, (batch,), generator=sampler)
        loss = training_loss(model, *batch_data(data, index, draw, active, device, ends))
        if not bool(loss.isfinite()):
            raise FloatingPointError("Nonfinite end-to-end source training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 100 == 0:
            print("CARRIER_STEP", side, arm, step, float(loss.detach()), float(grad), flush=True)
        if step in (1, steps) or step % 800 == 0:
            value = validate(model, data, held, batch, device)
            print("CARRIER_VALID", side, arm, step, value, flush=True)
            cost = .5 * (value[0] + value[1]) + .55 * value[2]
            if cost < best:
                best, selected, best_value = cost, step, value
                weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    with out.open("xb") as stream:
        torch.save(dict(side=side, arm=arm, seed=seed, step=selected, steps=steps, source=PAIR_RUN, probes=PROBE_RUN,
                        initialization="random_only", fit=len(use), held=len(held), params=params,
                        source_cost=best_value, state=weights), stream)
    print("CARRIER_FROZEN", side, arm, selected, flush=True)


def smoke(arms):
    torch.set_num_threads(2)
    for side, (n, _) in NATIVE.items():
        y = torch.randn(2, n, dtype=torch.complex64)
        x = torch.randn_like(y)
        u = torch.randn_like(y)
        active = torch.tensor([True, False])
        ends = torch.tensor([72, 128])
        for arm in arms:
            model = model_for(arm, side)
            loss = training_loss(model, y, .96 * y + .04 * u, x, x, x, active, u, y, x, ends)
            if not bool(loss.isfinite()):
                raise RuntimeError("Nonfinite source smoke")
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is None or not bool(p.grad.isfinite().all()):
                    raise RuntimeError(f"Nonfinite gradient {arm}/{side}/{name}")
            st = model(y, details=True)
            a = st.raw.action
            torch.testing.assert_close((a.apply(y).conj() * x).sum().real,
                                       (y.conj() * a.adjoint(x)).sum().real, atol=.002, rtol=.0001)
            torch.testing.assert_close(model(y), st.final * st.raw.scale)
            q = y / st.raw.scale
            torch.testing.assert_close(power(blocks(q - st.raw.before_direction)),
                                       power(blocks(q - st.measured)), atol=2e-6, rtol=2e-4)
        weights = torch.ones_like(y.real)
        weights[:, :24] = 0
        weights.requires_grad_()
        precision = torch.ones_like(y.real).unflatten(-1, (-1, min(n, 1024)))
        test = solve(st.raw.action, y, x, x + .1 * y, torch.full_like(weights[:, :1], .4),
                     weights, torch.ones_like(weights), precision, None)
        test.abs().square().mean().backward()
        if not bool(weights.grad.isfinite().all()):
            raise RuntimeError("Zero observation weights must have finite fitting derivatives")
    print("CARRIER_FULL_GRADIENT_AND_RECEIVE_ADJOINT_PASS", torch.__version__, flush=True)


def load_candidates(folder, side, seed, arms):
    result = []
    for arm in arms:
        raw = torch.load(folder / arm / "final.pt", map_location="cpu", weights_only=True)
        if (raw["side"], raw["arm"], raw["seed"], raw["initialization"], raw["source"], raw["probes"]) != (
                side, arm, seed, "random_only", PAIR_RUN, PROBE_RUN):
            raise ValueError("Wrong frozen same-side random checkpoint")
        model = model_for(arm, side).cuda().eval()
        model.load_state_dict(raw["state"], strict=True)
        result.append(model)
    return result


@torch.no_grad()
def predict(project, side, out, weights, batch, panel, seed, arms):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import evidence_conditioned_study as io
    from . import packet_dose_ladder as ladder
    from . import parallel_iq_direction as original

    strong = original.Fork(project, side)
    reader = identity.reader(project, side)
    models = load_candidates(weights, side, seed, arms)
    probe = torch.randn(2, NATIVE[side][0], device="cuda:0", dtype=torch.complex64)
    strong.smoke(probe)
    for model in models:
        logits = reader(model(probe))
        if logits.shape != (2, identity.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
            raise ValueError("Frozen recognizer and scratch checkpoint smoke failed")
    print("CARRIER_REAL_CHECKPOINT_NO_QUERY_PASS", side, panel, flush=True)
    ids, rx, day = ladder.selection(out, side, panel)
    ref = bench.load_npz(out / "clean.npz")["raw"]
    scores, wave = [], []
    for scene in bench.SCENES:
        x = bench.load_npz(out / f"{scene}.npz")
        if (str(x["side"]) != side or str(x["scene"]) != scene
                or any(not np.array_equal(x[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Source view changed registered packet order")
        rows, metrics = [], []
        for j in range(0, len(ids), batch):
            y = io.arr_tensor(x["raw"][j:j + batch], "cuda:0")
            clean = io.arr_tensor(ref[j:j + batch], "cuda:0")
            states = [model(y, details=True) for model in models]
            for s in states:
                q = y / s.raw.scale
                torch.testing.assert_close(power(blocks(q - s.raw.before_direction)),
                                           power(blocks(q - s.measured)), atol=2e-6, rtol=2e-4)
            outputs = [strong(y)[2], y, *(s.final * s.raw.scale for s in states),
                       *(s.measured * s.raw.scale for s in states),
                       *(s.raw.before_direction * s.raw.scale for s in states)]
            if arms == POLAR_ARMS:
                outputs.extend(polar_readouts(y, states[1], models[1]))
            logits = [reader(v) for v in outputs]
            if any(t.shape != (len(y), identity.CLASSES_PER_SIDE[side]) or not bool(t.isfinite().all()) for t in logits):
                raise ValueError("Nonfinite same-side frozen prediction")
            rows.append(np.asarray(torch.stack([t.argmax(1) for t in logits]).tolist(), dtype=np.int16))
            den = power(clean).clamp_min(1e-8)
            level = power(y).clamp_min(1e-8).sqrt()
            metrics.append(np.asarray(torch.stack([torch.stack((
                (power(v - clean) / den)[:, 0], (power(v - y).sqrt() / level)[:, 0]))
                for v in outputs]).tolist()))
        scores.append(np.concatenate(rows, -1))
        wave.append(np.concatenate(metrics, -1))
        print("CARRIER_PREDICTED", side, panel, scene, len(ids), flush=True)
    bench.save_npz(out / "predictions.npz", side=side, panel=panel, seed=seed, ids=ids, rx=rx, day=day,
                   views=bench.SCENES, modes=modes(arms), predictions=np.stack(scores), wave=np.stack(wave))
    print("CARRIER_PREDICTIONS_FROZEN", side, panel, flush=True)


def score(project, side, root, seed, arms):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import packet_dose_ladder as ladder
    from .packet_iq_policy import BASELINES, pair_summary

    labels = modes(arms)
    data = []
    for k in (0, 1):
        folder = root / f"panel{k}"
        ids, rx, day = ladder.selection(folder, side, k)
        f = bench.load_npz(folder / "predictions.npz")
        p, w = f["predictions"], f["wave"]
        if (str(f["side"]) != side or int(f["seed"]) != seed or int(f["panel"]) != k
                or tuple(f["views"]) != bench.SCENES or tuple(f["modes"]) != labels
                or p.shape != (7, len(labels), len(ids)) or p.min() < 0 or p.max() >= identity.CLASSES_PER_SIDE[side]
                or w.shape != (7, len(labels), 2, len(ids)) or not np.isfinite(w).all()
                or any(not np.array_equal(f[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Prediction matrix not fully frozen")
        data.append((ids, rx, p, w))
    if np.intersect1d(data[0][0], data[1][0]).size:
        raise ValueError("Independent source panels overlap")
    hits = [p == identity.source_truth(project, side, ids, rx)[None, None] for ids, rx, p, _ in data]

    def summary(correct, wave, rx):
        baseline = correct[:, 0]
        return {mode: dict(practical=pair_summary(correct[1:, k], baseline[1:], np.ones_like(baseline[1:]), rx),
                           clean_net=int(correct[0, k].sum() - baseline[0].sum()),
                           correct=correct[:, k].sum(-1).tolist(),
                           scene_net=(correct[:, k].sum(-1) - baseline.sum(-1)).tolist(),
                           nmse=float(wave[1:, k, 0].mean()), edit_rms=float(wave[1:, k, 1].mean()))
                for k, mode in enumerate(labels)}

    panels = [summary(z, row[3], row[1]) for z, row in zip(hits, data, strict=True)]
    combined = summary(np.concatenate(hits, -1), np.concatenate([row[3] for row in data], -1),
                       np.concatenate([row[1] for row in data]))
    qualify = {arm: bool(all(z[arm]["practical"]["net"] > 0 and z[arm]["clean_net"] >= 0 for z in panels)
                         and combined[arm]["practical"]["ci95_pp"][0] > 0) for arm in arms}
    bench.write_json(root / "carrier_band_scores.json", dict(side=side, baseline=BASELINES[side],
                     seed=seed, scenes=bench.SCENES, panels=panels, combined=combined, qualify=qualify))
    print("CARRIER_TRUTH_LAST_COMPLETE", side, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "predict", "score", "smoke"))
    p.add_argument("side", choices=tuple(NATIVE))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=MODEL_SEED)
    p.add_argument("--panel", type=int, choices=(0, 1))
    p.add_argument("--models", type=Path)
    family = p.add_mutually_exclusive_group()
    family.add_argument("--complement", action="store_true")
    family.add_argument("--polar", action="store_true")
    a = p.parse_args()
    arms = POLAR_ARMS if a.polar else COMPLEMENT_ARMS if a.complement else BASE_ARMS
    if a.stage == "fit":
        fit(a.project, a.side, a.root, a.arm, a.seed, a.steps, a.batch)
    elif a.stage == "predict":
        predict(a.project, a.side, a.root, a.models, a.batch, a.panel, a.seed, arms)
    elif a.stage == "score":
        score(a.project, a.side, a.root, a.seed, arms)
    else:
        smoke(arms)


if __name__ == "__main__":
    main()
