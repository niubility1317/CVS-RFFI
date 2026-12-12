"""Learn single-view branch corrections using paired, signed simulator-noise interventions."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_output_counterfactual as cf
from . import pawr_split_orthogonal_shape as h
from . import pawr_split_component_transfer as trace


q, u, weak = h.q, h.u, h.weak
SEED, STEPS = 2026122283, 2400
TAG = "PAWR_OUTPUT_REVERSAL"
VARIANTS = ("sum", "assigned", "protected")
PRIMARY = "protected"
RADIUS = .024


def rms(x):
    return cf._power(x).clamp_min(1e-14).sqrt()


class CorrectionPath(nn.Module):
    """Single-observation, rotation-equivariant local update with 53 samples of context."""
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(channels*2, 32, 5, padding=2), nn.SiLU(),
                                    nn.Conv1d(32, 32, 5, padding=6, dilation=3), nn.SiLU(),
                                    nn.Conv1d(32, 32, 5, padding=18, dilation=9), nn.SiLU(),
                                    nn.Conv1d(32, 2, 1))
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.normal_(self.layers[-1].weight, std=.01)

    def forward(self, values, rotation):
        z = values*rotation[:, None].conj()
        real, imag = self.layers(torch.cat((z.real, z.imag), 1)).unbind(1)
        return .01*torch.complex(real, imag)*rotation


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.common = CorrectionPath(3)
        self.arms = nn.ModuleList((CorrectionPath(5), CorrectionPath(5)))

    def forward(self, states, ref):
        # Each arm sees the same aligned input, the given reference and only its own stages.
        rot = ref/ref.abs().clamp_min(1e-7)
        previous = torch.cat((ref[:, :1], ref[:, :-1]), -1)
        context = torch.stack((states[:, 0], ref, previous), 1)
        parts = [self.common(context, rot)]
        for k, path in enumerate(self.arms):
            parts.append(path(torch.cat((context, states[:, 1+2*k:3+2*k]), 1), rot))
        return torch.stack(parts, 1)


def limit(parts, ref):
    """One smooth joint RMS limit relative to this endpoint, recomputed on each removal."""
    return parts / torch.sqrt(1+(rms(parts.sum(-2))/(RADIUS*rms(ref))).square()).unsqueeze(-2)


def objective(prediction, target, reference, mode):
    rendered = limit(prediction, reference)
    joint, assigned = cf.component_loss(rendered, target, reference)
    goal = target.sum(-2)
    if mode == "sum":
        return joint
    value = joint+.0003*assigned
    if mode == "assigned":
        return value
    if mode != "protected":
        raise ValueError("Unknown output objective")
    # Same scale as the full joint error. Removing a head entails a new dose calculation.
    err = cf._power(rendered.sum(-2)-goal)
    for keep in (1, 2):
        other = limit(prediction[..., [0, keep], :], reference).sum(-2)
        harm = (err-cf._power(other-goal).detach()).clamp_min(0)
        value = value+.8*(harm/cf._power(reference).clamp_min(1.e-12)).mean()
    return value


@torch.no_grad()
def prepare(project, side, bank, ids, stack, batch):
    blocks, stats = [], []
    for view, (observed, signal, clean) in enumerate(trace.trace_views(project, side, bank, ids)):
        kept, minimum = 0, 1.
        for x, z, truth in zip(observed.split(batch), signal.split(batch), clean.split(batch), strict=True):
            inputs = cf.training_triplet(x.cuda(), z.cuda())
            _, _, all_states, lag = weak.stages(*stack[:2], inputs.flatten(0, 1))
            # Never ask an arm to explain an unpaired discontinuous time-origin change as noise.
            lag = lag.reshape(len(x), 3)
            usable = (lag == lag[:, :1]).all(1)
            if not usable.any():
                continue
            states = all_states.reshape(len(x), 3, 5, -1)[usable]
            endpoints = states[:, :, (2, 4)].transpose(1, 2)
            targets, coherence = cf.output_targets(endpoints, truth.cuda()[usable])
            if not torch.isfinite(targets).all():
                raise ValueError("Nonfinite output supervision")
            minimum = min(minimum, float(coherence.amin()))
            kept += len(states)
            blocks.append((states[:, :2].contiguous().cpu(), targets.cpu()))
        if (view == 0 and kept != 1800) or not kept:
            raise ValueError("Lost the clean role or an entire training condition")
        stats.append(dict(total=len(clean), used=kept, min_coherence=minimum))
        print(TAG+"_PAIRS", side, view, kept, len(clean), flush=True)
    return [torch.cat(t) for t in zip(*blocks, strict=True)], stats


def sample(values, rng, count=24, device="cuda"):
    # Same crop for signs, reference positions and labels. Full packets are used in evaluation.
    states, targets = values
    size = states.shape[-1]
    ids = torch.randint(len(states), (count,), generator=rng)
    offsets = torch.randint(size-255, (count, 1), generator=rng)
    cols = offsets+torch.arange(256)
    def crop(x):
        return x.movedim(-1, 1)[ids[:, None], cols].movedim(1, -1).to(device)
    state = crop(states)
    target = crop(targets)
    reference = state[:, :, (2, 4)].transpose(1, 2)
    packed = state[:, None].expand(-1, 2, -1, -1, -1)
    return packed, reference, target


def estimate(net, states, reference):
    scale = rms(reference)
    packed = states/scale.unsqueeze(-2)
    result = net(packed.reshape(-1, 5, states.shape[-1]), (reference/scale).reshape(-1, states.shape[-1]))
    return result.reshape(*reference.shape[:-1], 3, reference.shape[-1])*scale.unsqueeze(-2)


def fit(values, mode):
    torch.manual_seed(SEED)
    net = Recovery().cuda()
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0012, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=2.e-5)
    checkpoints = []
    for step in range(1, STEPS+1):
        states, reference, target = sample(values, rng)
        prediction = estimate(net, states, reference)
        loss = objective(prediction, target, reference, mode)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1, STEPS//2, STEPS):
            checkpoints.append((step, float(loss.detach())))
            print(TAG+"_FIT", mode, *checkpoints[-1], flush=True)
    return net.eval().requires_grad_(False), checkpoints


def corrections(model, states, ref, allow):
    raw = estimate(model, states, ref)*allow[:, None, None]
    even, first, second = limit(raw, ref).unbind(1)
    # The legacy phase slot is zero. The first public slot carries the full even component.
    parts = h.window(torch.stack((even, torch.zeros_like(even), first, second), 1)).transpose(1, 2)
    refits = torch.stack([limit(raw[:, [0, keep]], ref).sum(1) for keep in (2, 1)], 1)
    return parts, h.window(refits)


def predict(data, choice, models):
    pair = data["pair"]
    states = data["t"]
    idx = torch.arange(len(pair), device=pair.device)
    axis = h.window(data["menu"][:, :, 2]-pair)
    result = []
    for model in models:
        left, right = [corrections(model, states, pair[:, k], data["allow"][:, k]) for k in (0, 1)]
        parts, other = [h.d.select_role((a, b), choice) for a, b in zip(left, right, strict=True)]
        endpoints = pair+torch.stack((left[1][:, 1], right[1][:, 0]), 1).flatten(-2)
        result.append(h.readouts(parts, other, pair[idx, choice], axis[idx, choice], endpoints))
    return tuple(torch.stack(v, 1) for v in zip(*result, strict=True))


def run(project, side, out):
    start = time.perf_counter()
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 12
    torch.manual_seed(SEED)
    with torch.no_grad():
        u.smoke(side, stack, gate)
        frame = h.d.old.p.s.parent_models(project, side)
        parent = h.d.f.load_parent(project, side)
        y = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        data = h.d.r.grid(y, stack, gate, parent, frame)
        if not torch.equal(data["t"][:, (2, 4)], data["pair"]):
            raise ValueError("Wrong stage order")
        trial = predict(data, torch.tensor([0, 1, 0], device=y.device), [Recovery().cuda()])
        if not all(torch.isfinite(x).all() for x in trial):
            raise ValueError("Nonfinite no-query waveform")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, _, _, _ = weak.roles(project, side)
    values, stats = prepare(project, side, bank, ids, stack, batch)
    nets, history, parameters = [], {}, {}
    for key in VARIANTS:
        model, log = fit(values, key)
        nets.append(model)
        history[key] = log
        parameters[key] = sum(v.numel() for v in model.parameters())
        q.compact.save(out/f"{key}.pt", dict(seed=SEED, side=side, mode=key, steps=STEPS,
                                             train=len(ids), state=model.state_dict()))
    del values
    elapsed = time.perf_counter()-start
    print(TAG+"_FROZEN", side, elapsed, parameters, flush=True)
    panels = h.evaluate(project, side, out, stack, gate, frame, batch, nets, predictor=predict,
                        order=VARIANTS, start_draw=12, tag=TAG, group_limit=1)
    if len(panels) != 1 or panels[0]["results"]["redraw"]["rows"] != 2700:
        raise ValueError("Missing preregistered source-U group")
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, train=len(ids), steps=STEPS, seed=SEED, primary=PRIMARY, methods=VARIANTS,
        history=history, params=parameters, radius=RADIUS, archive_seed=h.a.SEED,
        additional_draws=[12, 13, 14], training_views=stats, hold=[450], panels=panels,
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
