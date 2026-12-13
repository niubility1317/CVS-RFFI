"""Fit direction changes within each V17 arm using paired IQ at a fixed window dose."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_private_directions as v

p, h, q, u, d = v.p, v.h, v.q, v.u, v.d
r = p.r
PARENT = "20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01"
COMMIT = "a0bdad9935dd809b82b746e972972a324c3c30ea"
TAG = "PAWR_BRANCH_BENDING"
SEED, STEPS = 2026122333, 2400
VARIANTS = ("expanded", "individual", "protected", "paired")
PRIMARY = "paired"
DOSE = .003
TURN = .65


def frozen(project, side):
    folder = project/"runs"/PARENT
    if (folder/"CODE_COMMIT").read_text().strip() != COMMIT:
        raise ValueError("Unexpected direction parent")
    ck = torch.load(folder/side/"decisions.pt", map_location="cpu", weights_only=True)
    if (ck["side"], ck["parent"], ck["seed"], ck["fit"], tuple(ck["variants"])) != (
            side, v.PARENT, v.SEED, 960, v.VARIANTS):
        raise ValueError("Wrong direction fit, packet role or parent")
    return v.frozen(project, side), [v.c.deploy([bank], "cuda")[0] for bank in ck["params"]]


def product(x, y):
    return (x.conj()*y).real.mean(-1, keepdim=True)


def bend(unit, change):
    """A bounded real rotation; never reverse an entire trusted update."""
    tangent = change-unit*product(unit, change)/product(unit, unit).clamp_min(1.e-12)
    tangent = TURN*tangent/(1.+product(tangent, tangent)).sqrt()
    result = unit+tangent
    return result/r.rms(result)


class Adapter(nn.Module):
    """Two independent local fields. No opposite-arm stage input or shared weights."""
    def __init__(self):
        super().__init__()
        self.paths = nn.ModuleList([r.CorrectionPath(6) for _ in range(2)])

    def forward(self, states, ref, prior):
        # prior contains standalone V17 corrections at the deployed dose, D then G.
        base = h.window(ref)
        power = r.rms(base)
        unit = prior/(power[:, None]*DOSE)
        rotate = ref/ref.abs().clamp_min(1.e-7)
        context = torch.stack((states[:, 0], ref, torch.cat((ref[:, :1], ref[:, :-1]), -1)), 1)
        updates = []
        for k, path in enumerate(self.paths):
            own = states[:, 1+2*k:3+2*k]
            inputs = torch.cat((torch.cat((context, own), 1)/r.rms(ref)[:, None],
                                unit[:, k:k+1].flatten(-2)), 1)
            residual = h.window(100.*path(inputs, rotate))
            updates.append(bend(unit[:, k], residual))
        return torch.stack(updates, 1)*DOSE*power[:, None]*(prior.abs().amax(-1, True) > 0)


def combine(solo, ref):
    # Keep both single-arm interventions and the sum at the same window energy.
    ratio = DOSE*r.rms(h.window(ref))/r.rms(solo.sum(1))
    return solo*ratio[:, None]


def advantage(changes, error, ref):
    """Exact local reduction in squared error, relative to the local achievable scale."""
    numerator = 2*product(changes, error)-product(changes, changes)
    step = DOSE*r.rms(h.window(ref))[:, None]
    return (numerator/(2*step*(r.rms(error)+.02*step/DOSE)).clamp_min(1.e-12)).squeeze(-1)


def loss_terms(solo, prior, error, ref, mode):
    # All rows are ordered by [physical, reference, noise sign].
    joint = combine(solo, ref).sum(1, keepdim=True)
    choices = torch.cat((solo, joint), 1)
    gain = advantage(choices, error, ref)
    base = -gain.mean()
    if mode == "individual":
        return base
    if mode not in ("protected", "paired"):
        raise ValueError("Unknown loss")
    with torch.no_grad():
        old = torch.cat((prior, combine(prior, ref).sum(1, keepdim=True)), 1)
        before = advantage(old, error, ref)
    # Penalize actual losses and losing a previous useful correction, per window.
    lost = (before.clamp_min(0.)-gain).clamp_min(0.)
    # Don't teach the stronger path to become worse just to equalize its partner.
    regret = (gain[:, :2].detach().amax(1)-gain[:, 2]).clamp_min(0.)
    value = base+1.25*lost.mean()+.6*regret.mean()
    if mode == "paired":
        # Opposite simulated noise, same signal, time origin and reference family.
        improvement = (gain-before).unflatten(0, (-1, 2))
        worst = improvement.amin(1)
        value = value+.9*(-worst).clamp_min(0.).mean()+.25*improvement.diff(dim=1).abs().mean()
    return value


@torch.no_grad()
def cache(values, parent, batch):
    states, terms = values
    priors = []
    for block in states.split(batch):
        x = block.flatten(0, 1).cuda()
        data = dict(t=x, pair=x[:, (2, 4)], allow=torch.ones(len(x), 2, dtype=torch.bool, device=x.device))
        solos = [v.role_updates(data, role, *parent)[1][:, 1].flip(1) for role in (0, 1)]
        priors.append(torch.stack(solos, 1).unflatten(0, (-1, 2)).transpose(1, 2).contiguous().cpu())
    return states, terms, torch.cat(priors)


def sample(values, rng, count, device="cuda"):
    indices = torch.randint(len(values[0]), (count,), generator=rng)
    x, terms, prior = [value.index_select(0, indices).to(device) for value in values]
    ref = x[:, :, (2, 4)].transpose(1, 2)
    target = p.projector(terms, ref).sum(-2)
    states = x[:, None].expand(-1, 2, -1, -1, -1)
    return (states.flatten(0, 2), ref.flatten(0, 2), prior.flatten(0, 2),
            h.window(target.flatten(0, 2))[:, None])


def fit(values, mode, count):
    torch.manual_seed(SEED)
    net = Adapter().cuda()
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0012, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=2.e-5)
    history = []
    for step in range(1, STEPS+1):
        x, ref, prior, error = sample(values, rng, count)
        updated = net(x, ref, prior)
        loss = loss_terms(updated, prior, error, ref, mode)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1, 600, 1200, 1800, STEPS):
            history.append([step, float(loss.detach())])
            print(TAG+"_FIT", mode, *history[-1], flush=True)
    return net.eval().requires_grad_(False), history


def role(data, k, parent, models):
    parts, rem, _, _ = v.role_updates(data, k, *parent)
    solo = rem[:, 1].flip(1)
    ref = data["pair"][:, k]
    keep = [parts[:, 1]]
    sols = [solo]
    for model in models:
        value = model(data["t"], ref, solo)
        kept = combine(value, ref)
        keep.append(torch.cat((torch.zeros_like(kept), kept), 1).transpose(1, 2))
        sols.append(value)
    return torch.stack(keep, 1), torch.stack(sols, 1)


def predict(data, choice, models, recorder=None):
    parent, adapters = models
    pair = data["pair"]
    both = [role(data, k, parent, adapters) for k in (0, 1)]
    parts, solo = [d.select_role(tuple(t), choice) for t in zip(*both, strict=True)]
    ref = u.at(pair, choice)
    axis = h.window(u.at(data["menu"][:, :, 2], choice)-ref)
    active = u.at(data["allow"], choice)
    target = DOSE*r.rms(h.window(ref))*active[:, None, None]
    all_updates = torch.cat((parts.sum(3).unsqueeze(2), solo), 2)
    error = (r.rms(all_updates)-target[:, None, None]).abs().amax((2, 3, 4))
    if error.amax() > 1.e-6:
        raise ValueError("Unmatched solo or combined window RMS")
    result = []
    for j in range(len(adapters)+1):
        endpoints = pair+torch.stack((both[0][1][:, j, 0], both[1][1][:, j, 1]), 1).flatten(-2)
        result.append(h.readouts(parts[:, j], solo[:, j].flip(1), ref, axis, endpoints))
    if recorder is not None:
        unit = solo/r.rms(solo)
        angle = product(unit[:, :1], unit).squeeze(-1).mean(-1)
        agreement = product(unit[:, :, 0], unit[:, :, 1]).flatten(-2).mean(-1)
        recorder.append(tuple(z.cpu() for z in (active, error, angle, agreement)))
    return tuple(torch.stack(t, 1) for t in zip(*result, strict=True))


def audit(records):
    active, err, cosine, agreement = [torch.cat(z).unflatten(0, (13, 450)) for z in zip(*records, strict=True)]
    if not all(torch.isfinite(z).all() for z in (err, cosine, agreement)):
        raise ValueError("Nonfinite direction statistics")
    result = {}
    for name, block in (("clean", slice(1)), ("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        ok = active[block]
        result[name] = {}
        for j, key in enumerate(VARIANTS):
            x, y = cosine[block, :, j][ok], agreement[block, :, j][ok]
            result[name][key] = dict(active=len(x), dose_error=float(err[block, :, j].amax()),
                                     cos_to_parent=x.mean(0).tolist() if len(x) else None,
                                     cos_arms=float(y.mean()) if len(y) else None,
                                     opposed=int((y < -.5).sum()), aligned=int((y > .9).sum()))
    return result


def run(project, side, out):
    start = time.perf_counter()
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch, count = (48, 24) if side == "wisig" else (16, 6)
    torch.manual_seed(SEED)
    with torch.no_grad():
        u.smoke(side, stack, gate)
        frame = d.old.p.s.parent_models(project, side)
        parent = frozen(project, side)
        old = d.f.load_parent(project, side)
        y = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        data = d.r.grid(y, stack, gate, old, frame)
        if not torch.equal(data["t"][:, (2, 4)], data["pair"]):
            raise ValueError("Wrong stage order")
        trial = predict(data, torch.tensor([0, 1, 0], device=y.device), (parent, [Adapter().cuda()]))
        if not all(torch.isfinite(z).all() for z in trial):
            raise ValueError("Nonfinite no-query trial")
        print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, ids, _, _, _ = h.weak.roles(project, side)
    values, stats = r.prepare(project, side, bank, ids, stack, batch)
    values = cache(values, parent, batch)
    print(TAG+"_CACHED", side, len(values[0]), flush=True)
    nets, history = [], {}
    for kind in VARIANTS[1:]:
        net, log = fit(values, kind, count)
        nets.append(net)
        history[kind] = log
        q.compact.save(out/f"{kind}.pt", dict(side=side, seed=SEED, parent=PARENT, mode=kind,
                                             train=len(ids), steps=STEPS, state=net.state_dict()))
    del values
    elapsed = time.perf_counter()-start
    params = sum(z.numel() for z in nets[0].parameters())
    print(TAG+"_FROZEN", side, elapsed, params, flush=True)
    records = []
    def record(data, choice, models):
        return predict(data, choice, models, records)
    panels = h.evaluate(project, side, out, stack, gate, frame, batch, (parent, nets), predictor=record,
                        order=VARIANTS, start_draw=21, tag=TAG, group_limit=1)
    if len(panels) != 1 or panels[0]["results"]["redraw"]["rows"] != 2700:
        raise ValueError("Missing matched group")
    q.dual.bench.write_json(out/"source-u.json", dict(
        side=side, parent=PARENT, seed=SEED, train=len(ids), steps=STEPS, methods=VARIANTS,
        primary=PRIMARY, params=params, training_views=stats, history=history, dose=DOSE,
        archive_seed=h.a.SEED, additional_draws=[21, 22, 23], hold=[450], panels=panels,
        direction=audit(records), training_seconds=elapsed, elapsed_seconds=time.perf_counter()-start,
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
