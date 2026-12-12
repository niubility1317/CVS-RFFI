"""Separate packet-wide gain, suppress common branch errors and realign paired supervision."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_output_reversal as r

cf, h, weak, u, q = r.cf, r.h, r.weak, r.u, r.q
SEED, STEPS = 2026122293, 2400
TAG = "PAWR_PACKET_PROJECTION"
VARIANTS = ("tangent", "decorrelated", "local")
PRIMARY = "local"
RADIUS = .024
TARGET_KNEE = .08


def projector(parts, ref):
    """Remove the complex scalar component from every path in the actual packet frame."""
    z = ref.unsqueeze(-2)
    coefficient = (z.conj()*parts).mean(-1, True)/cf._power(z).clamp_min(1e-12)
    return parts-coefficient*z


def local_turn(desired, ref):
    """Paired supervision only. Neighbour support must agree in two sampling parities."""
    target, observed = h.window(desired), h.window(ref)
    votes = []
    for parity in (0, 1):
        x, z = target[..., parity::2], observed[..., parity::2]
        corr = (x.conj()*z).mean(-1)/(r.rms(x)*r.rms(z)).squeeze(-1)
        votes.append(corr)
    vote = (votes[0]+votes[1])*.5
    support = (votes[0]*votes[1].conj()).real.clamp(0, 1)
    left = torch.cat((vote[..., :1], vote[..., :-1]), -1)
    right = torch.cat((vote[..., 1:], vote[..., -1:]), -1)
    local = .5*vote+.25*(left+right)
    match = (local.conj()*vote).real.clamp(0, 1)
    # Preserve the local envelope. No rotation in windows with inconsistent parity evidence.
    turn = torch.polar(torch.ones_like(vote.real), torch.angle(local)*(support*match).sqrt())
    return (target*turn[..., None]).flatten(-2)


@torch.no_grad()
def targets(parts, ref, mode):
    if mode == "local":
        clean = ref+parts.sum(-2)
        parts = parts.clone()
        parts[..., 1, :] += local_turn(clean, ref)-clean
    centered = projector(parts, ref)
    # Smoothly bound the training influence of incoherent large IQ targets, before fitting.
    strength = r.rms(centered.sum(-2))/r.rms(ref)
    return centered/torch.sqrt(1+(strength/TARGET_KNEE).square()).unsqueeze(-2)


def moment(a, b):
    return (a.conj()*b).real.mean(-1)


def penalty(parts, ref):
    """Do not reward large cancelling updates or pay twice for near-duplicate directions."""
    a, b = h.window(parts[..., 1, :]), h.window(parts[..., 2, :])
    scale = cf._power(ref).clamp_min(1.e-12)
    aa, bb, ab = moment(a, a), moment(b, b), moment(a, b)
    common = ab.square()/(aa+bb+.003**2*scale)
    return ((2*(-ab).clamp_min(0)+common)/scale).mean()


def objective(centered, target, ref, mode):
    # Supervise raw proposals, rather than making the saturating inference map the only loss.
    joint, assigned = cf.component_loss(centered, target, ref)
    loss = joint+.0003*assigned
    if mode in ("decorrelated", "local"):
        loss = loss+.8*penalty(centered, ref)
    elif mode != "tangent":
        raise ValueError("Unknown projection treatment")
    return loss


def estimate(net, states, ref):
    return projector(r.estimate(net, states, ref), ref)


def render(centered, ref):
    """Set the common packet gain by equal-RMS normalization after adding the tangent vector."""
    limited = r.limit(centered, ref)
    ratio = cf._power(limited.sum(-2))/cf._power(ref).clamp_min(1.e-12)
    amplitude = (1+ratio).rsqrt()
    shared, d, g = (limited*amplitude.unsqueeze(-2)).unbind(-2)
    # Report local radial and phase interventions separately. RMS is purely radial.
    unit = ref/ref.abs().clamp_min(1e-12)
    phase = 1j*unit*(shared*unit.conj()).imag
    radial = shared-phase+(amplitude-1)*ref
    return torch.stack((radial, phase, d, g), -2)


def sample(values, rng, count, device="cuda"):
    states, terms = values
    take = torch.randint(len(states), (count,), generator=rng)
    block, target = [x.index_select(0, take).to(device) for x in (states, terms)]
    ref = block[:, :, (2, 4)].transpose(1, 2)
    return block[:, None].expand(-1, 2, -1, -1, -1), ref, target


def fit(values, mode, count):
    torch.manual_seed(SEED)
    net = r.Recovery().cuda()
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0012, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=2.e-5)
    checkpoints = []
    for step in range(1, STEPS+1):
        states, ref, terms = sample(values, rng, count)
        prediction = estimate(net, states, ref)
        target = targets(terms, ref, mode)
        loss = objective(prediction, target, ref, mode)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1, 600, 1200, 1800, STEPS):
            checkpoints.append((step, float(loss.detach())))
            print(TAG+"_FIT", mode, *checkpoints[-1], flush=True)
    return net.eval().requires_grad_(False), checkpoints


def corrections(net, states, ref, allow):
    raw = estimate(net, states, ref)*allow[:, None, None]
    all_parts = render(raw, ref)
    refits = []
    for keep in (2, 1):
        retained = torch.stack((raw[:, 0], raw[:, keep], torch.zeros_like(raw[:, 0])), 1)
        refits.append(render(retained, ref).sum(1))
    return h.window(all_parts).transpose(1, 2), h.window(torch.stack(refits, 1))


def evidence(parts, ref):
    """Signed real cosines and true packet gain fractions, measured without recognition."""
    shared, norm, a, b = parts.transpose(1, 2).flatten(-2).unbind(1)
    full = shared+norm+a+b
    scale = r.rms(ref).squeeze(-1)
    d, g = (r.rms(x).squeeze(-1) for x in (a, b))
    cosine = moment(a, b)/(d*g).clamp_min(1.e-16)
    projected = torch.stack([((ref.conj()*x).mean(-1).abs()/scale.square()) for x in (a, b)], -1)
    return torch.stack((cosine, d/scale, g/scale, r.rms(full).squeeze(-1)/scale,
                        projected.amax(1), (r.rms(full+ref).squeeze(-1)/scale-1).abs()), -1)


def predict(data, choice, models, recorder=None):
    pair, states = data["pair"], data["t"]
    idx = torch.arange(len(pair), device=pair.device)
    axis = h.window(data["menu"][:, :, 2]-pair)
    result, diagnostics = [], []
    for net in models:
        left, right = [corrections(net, states, pair[:, k], data["allow"][:, k]) for k in (0, 1)]
        parts, other = [h.d.select_role((a, b), choice) for a, b in zip(left, right, strict=True)]
        endpoints = pair+torch.stack((left[1][:, 1], right[1][:, 0]), 1).flatten(-2)
        ref = pair[idx, choice]
        diagnostics.append(evidence(parts, ref))
        result.append(h.readouts(parts, other, ref, axis[idx, choice], endpoints))
    if recorder is not None:
        recorder.append(torch.stack(diagnostics, 1).cpu())
    return tuple(torch.stack(v, 1) for v in zip(*result, strict=True))


def diagnostics(records):
    z = torch.cat(records, 0).reshape(13, 450, len(VARIANTS), 6)
    if not torch.isfinite(z).all() or z[..., 4:].amax() > 2e-5:
        raise ValueError("Nonfinite cosine or nonzero packet component")
    panels = {}
    for scope, region in (("clean", slice(1)), ("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        panels[scope] = {}
        for j, model in enumerate(VARIANTS):
            x = z[region, :, j].flatten(0, 1)
            cosine, a, b, total, leak, rms_error = x.unbind(-1)
            ok = (a > 1.e-6) & (b > 1.e-6)
            panels[scope][model] = dict(
                eligible=int(ok.sum()), negative=int((ok & (cosine < 0)).sum()),
                opposed=int((ok & (cosine < -.5)).sum()), aligned=int((ok & (cosine > .9)).sum()),
                near_cap=int((ok & (total >= .99*RADIUS)).sum()),
                max_gain_leak=float(leak.max()), max_rms_error=float(rms_error.max()))
    return panels


def run(project, side, out):
    start = time.perf_counter()
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 12
    count = 24 if side == "wisig" else 6
    torch.manual_seed(SEED)
    with torch.no_grad():
        u.smoke(side, stack, gate)
        frame = h.d.old.p.s.parent_models(project, side)
        parent = h.d.f.load_parent(project, side)
        y = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        data = h.d.r.grid(y, stack, gate, parent, frame)
        if not torch.equal(data["t"][:, (2, 4)], data["pair"]):
            raise ValueError("Wrong stage order")
        trial = predict(data, torch.tensor([0, 1, 0], device=y.device), [r.Recovery().cuda()])
        if not all(torch.isfinite(x).all() for x in trial):
            raise ValueError("Nonfinite no-query waveform")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, _, _, _ = weak.roles(project, side)
    values, stats = r.prepare(project, side, bank, ids, stack, batch)
    nets, history, parameters = [], {}, {}
    for key in VARIANTS:
        model, log = fit(values, key, count)
        nets.append(model)
        history[key] = log
        parameters[key] = sum(v.numel() for v in model.parameters())
        q.compact.save(out/f"{key}.pt", dict(seed=SEED, side=side, mode=key, steps=STEPS,
                                             train=len(ids), state=model.state_dict()))
    del values
    elapsed = time.perf_counter()-start
    print(TAG+"_FROZEN", side, elapsed, parameters, flush=True)
    records = []
    def record(data, choice, models):
        return predict(data, choice, models, records)
    panels = h.evaluate(project, side, out, stack, gate, frame, batch, nets, predictor=record,
                        order=VARIANTS, start_draw=15, tag=TAG, group_limit=1)
    if len(panels) != 1 or panels[0]["results"]["redraw"]["rows"] != 2700:
        raise ValueError("Missing preregistered source-U group")
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, train=len(ids), steps=STEPS, seed=SEED, primary=PRIMARY, methods=VARIANTS,
        history=history, params=parameters, radius=RADIUS, archive_seed=h.a.SEED,
        additional_draws=[15, 16, 17], training_views=stats, hold=[450], panels=panels,
        full_packet_batch=count, direction=diagnostics(records),
        training_seconds=elapsed, elapsed_seconds=time.perf_counter()-start,
        peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("scan",))
    ap.add_argument("side", choices=("wisig", "lora"))
    ap.add_argument("project", type=Path)
    ap.add_argument("run", type=Path)
    cfg = ap.parse_args()
    destination = cfg.run/cfg.side
    if any(destination.glob("*.pt")) or any(destination.glob("*.json")):
        raise FileExistsError("Existing output")
    run(cfg.project, cfg.side, destination)
    print(TAG+"_U_COMPLETE", cfg.side, flush=True)
