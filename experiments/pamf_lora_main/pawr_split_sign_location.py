"""Matched nominal, signed and misplaced segment counterfactuals of the frozen V14 gate."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_coded_segments as c


d, h, q, u = c.d, c.h, c.q, c.u
TAG = "PAWR_SIGN_LOCATION"
SEED = 2026122313
PARENT = "20261213-phase1-pawr-coded-segments-lora-wisig-s2026122303-r01"
COMMIT = "adc0e25ad2bfc06d30334307b35e6593a67bf6dd"
DOSES = (.003, .006, .012, .024)
NAMES = ("v14", "invert_d", "invert_g", "invert_pair", "shift_half", "pooled",
         "plus_plus", "plus_minus", "minus_plus", "minus_minus", "solo_d", "solo_g")


def restore(project, side):
    net = c.frozen(project, side)
    root = project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip() != COMMIT:
        raise ValueError("Incorrect coded gate release")
    checkpoint = torch.load(root/side/"decisions.pt", map_location="cpu", weights_only=True)
    if (checkpoint["side"] != side or checkpoint["parent"] != c.PARENT or checkpoint["seed"] != c.SEED
            or checkpoint["fit"] != 960 or tuple(checkpoint["variants"]) != c.VARIANTS):
        raise ValueError("Gate fit, prior or source mismatch")
    return net, c.deploy(checkpoint["params"], "cuda")


def directions(scores):
    packet, local, _ = scores.unbind(1)
    changes = local.new_tensor(((1, 1), (1, -1), (-1, 1), (-1, -1)))
    fixed = changes[None, :, :, None].expand(len(local), -1, -1, c.SECTIONS)
    flip = local[:, None]*fixed[:, [0, 2, 1, 3]]
    solo = local[:, None]*torch.eye(2, device=local.device)[None, :, :, None]
    return torch.cat((flip, local.roll(c.SECTIONS//2, -1)[:, None], packet[:, None], fixed, solo), 1)


def counterfactual(ref, fields, scores, active):
    signs = directions(scores).repeat_interleave(fields.shape[2]//c.SECTIONS, -1)
    waves = fields[:, None]*signs[..., None]
    nominal = c.DOSE*c.r.rms(h.window(ref))[:, None]
    multiplier = nominal/c.r.rms(waves.sum(2))
    # Same accumulation order as the two zero common slots and the two signed arms.
    kept = waves*multiplier[:, :, None]
    joint = torch.cat((torch.zeros_like(kept), kept), 2).transpose(2, 3).sum(3)
    factor = nominal.new_tensor(DOSES)/c.DOSE
    edit = factor[None, :, None, None, None]*joint[:, None]
    dev = (h.rms(edit)-factor[None, :, None, None]*nominal[:, None, :, :, 0]*active[:, None, None, None]).abs()
    if not torch.isfinite(dev).all() or dev.amax() > 1.e-6:
        raise ValueError("Different active window or energy")
    return ref[:, None, None]+edit.flatten(-2), dev.amax()


def interventions(data, choice, models):
    raw = [c.arm_data(data, role, models[0]) for role in range(2)]
    features, inputs = [d.select_role(x, choice) for x in zip(*raw, strict=True)]
    ref = u.at(data["pair"], choice)
    action = c.signs(models[1], inputs)
    return counterfactual(ref, features, action, u.at(data["allow"], choice))


def contrast(a, b):
    change = a.int()-b.int()
    result = dict(delta=int(change.sum()), gain=int((change > 0).sum()), loss=int((change < 0).sum()))
    if len(a) == 6:
        result["draws"] = change.view(3, 2, 450).sum((1, 2)).tolist()
        result["sectors"] = change.view(3, 2, 450).sum((0, 2)).tolist()
    return result


def compare(control, hits, side):
    fixed = dict(native=control[..., 0 if side == "wisig" else 1], pawr=control[..., 2],
                 reference=control[..., 3])
    out = dict(rows=control[..., 0].numel(), controls={k: int(x.sum()) for k, x in fixed.items()}, doses=[])
    for j, dose in enumerate(DOSES):
        block = hits[:, :, j]
        columns = dict(zip(NAMES, block.unbind(-1), strict=True))
        main = columns["v14"]
        table = dict(dose=dose, count=int(main.sum()), controls={}, methods={})
        for key, value in columns.items():
            table["controls"][key] = contrast(main, value)
            table["methods"][key] = dict(count=int(value.sum()),
                                         **{k: contrast(value, x) for k, x in fixed.items()})
        for name, region in (("learned_polarities", slice(4)), ("fixed_polarities", slice(6, 10)),
                             ("any_action", slice(None))):
            best = block[..., region].any(-1)
            table[name] = dict(kept=int(best.sum()), missed_by_gate=int((best & ~main).sum()),
                               novel=int((best & ~fixed["native"] & ~fixed["pawr"]).sum()))
        table["new_over_fixed"] = int((main & ~block[..., 6:10].any(-1)).sum())
        table["new_over_baselines"] = int((main & ~fixed["native"] & ~fixed["pawr"]).sum())
        table["lost_both"] = int((~main & fixed["native"] & fixed["pawr"]).sum())
        table["joint_needed"] = int((main & ~fixed["reference"] & ~columns["solo_d"] & ~columns["solo_g"]).sum())
        table["vs_nominal"] = contrast(main, hits[:, :, 0, 0])
        out["doses"].append(table)
    action = hits[..., 0]
    out["dose_oracle"] = int(action.any(-1).sum())
    out["dose_or_skip_oracle"] = int((action.any(-1) | fixed["reference"]).sum())
    out["action_or_skip_oracle"] = int((hits.flatten(-2).any(-1) | fixed["reference"]).sum())
    return out

@torch.no_grad()
def run(project, side, out):
    begin = time.perf_counter()
    torch.manual_seed(SEED)
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    batch = 48 if side == "wisig" else 16
    u.smoke(side, stack, gate)
    models = restore(project, side)
    frame = d.old.p.s.parent_models(project, side)
    prior = d.f.load_parent(project, side)
    risk = h.z.frozen_risk(project, side)
    route = d.old.p.comparator(project, side)
    gate2 = d.pc.load_gate(project, side)
    control = q.compact.teacher(project, side)
    reader = q.dual.identity.reader(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]

    def block(y):
        data = d.r.grid(y, stack, gate, prior, frame)
        predicted = d.old.routes(data, route, risk)[:, d.old.ROUTES.index(d.old.PRIMARY)]
        choice = d.pc.shifted_reference(data, predicted, gate2)
        ref = u.at(data["pair"], choice)
        enabled, active = data["eligible"], u.at(data["allow"], choice)
        tests, error = interventions(data, choice, models)
        base = q.compact.forward(*control, y)
        fixed = torch.cat((data["raw"], base[:, None]), 1)
        fixed = q.study.classified(reader, fixed, batch, classes).argmax(2)
        probes = torch.cat((ref[:, None], tests.flatten(1, 2)), 1)
        guesses = torch.empty(probes.shape[:2], device=y.device, dtype=torch.long)
        if enabled.any():
            guesses[enabled] = q.study.classified(reader, probes[enabled], batch, classes).argmax(2)
        if (~enabled).any():
            guesses[~enabled] = reader(y[~enabled]).argmax(1)[:, None]
        outcomes = guesses[:, 1:].unflatten(1, (len(DOSES), len(NAMES)))
        return torch.cat((fixed, guesses[:, :1]), 1), outcomes, choice, enabled, active, error.expand(len(y))

    fake = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
    trial = block(fake)
    if trial[1].shape != (3, 4, 12) or not all(torch.isfinite(x).all() for x in trial):
        raise ValueError("Incomplete no-query probe")
    print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, rows = next(iter(h.a.panels(project, side)))
    record = []
    for i, wave in enumerate(h.views(project, side, bank, rows, 0, 15)):
        if not i:
            original = torch.cat([reader(w.cuda()).argmax(1).cpu() for w in wave.split(batch)])
        chunks = [tuple(t.cpu() for t in block(w.cuda())) for w in wave.split(batch)]
        result = [torch.cat(v) for v in zip(*chunks, strict=True)]
        result[0] = result[0] == original[:, None]
        result[1] = result[1] == original[:, None, None]
        record.append(tuple(result))
        print(TAG+"_VIEW", side, i, len(wave), flush=True)
    fixed, hits, choices, enabled, active, error = [torch.stack(v) for v in zip(*record, strict=True)]
    if hits.shape != (13, 450, 4, 12):
        raise ValueError("Unexpected source-U history")
    q.compact.save(out/"interventions.pt", dict(side=side, seed=SEED, parent=PARENT, names=NAMES, doses=DOSES,
                   fixed=fixed, hits=hits, choice=choices, enabled=enabled, active=active))
    results = {}
    for label, region in (("clean", slice(1)), ("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        results[label] = compare(fixed[region], hits[region], side)
        results[label].update(active=int(active[region].sum()), dose_error=float(error[region].amax()),
                              references=torch.bincount(choices[region].flatten(), minlength=2).tolist())
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, seed=SEED, parent=PARENT, train=0,
        hold=[450], primary="v14", archive_seed=h.a.SEED, additional_draws=[15, 16, 17],
        methods=NAMES, results=results, elapsed_seconds=time.perf_counter()-begin,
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
