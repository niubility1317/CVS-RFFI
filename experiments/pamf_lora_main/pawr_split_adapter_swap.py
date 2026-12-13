"""V21 versus V17 on a previous failing draw block and on unseen channel realizations."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_branch_bending as b
from .pawr_split_sign_location import contrast

h, d, q, u, r = b.h, b.d, b.q, b.u, b.r
PARENT = "20261213-phase1-pawr-branch-bending-lora-wisig-s2026122333-r02"
COMMIT = "e806b48c3d5312fda4a266ea18ebaf9f8c0814d1"
SEED = 2026122353
TAG = "PAWR_ADAPTER_SWAP"
ACTIONS = h.ACTIONS[:9]
NAMES = tuple(f"{key}_{k}" for key in ("v17", "v21") for k in ACTIONS)+("bend_d", "bend_g")


def restore(project, side):
    folder = project/"runs"/PARENT
    if (folder/"CODE_COMMIT").read_text().strip() != COMMIT:
        raise ValueError("Different branch training run")
    state = torch.load(folder/side/"paired.pt", weights_only=True, map_location="cpu")
    if (state["parent"], state["side"], state["mode"], state["steps"], state["train"], state["seed"]) != (
            b.PARENT, side, b.PRIMARY, b.STEPS, 1800, b.SEED):
        raise ValueError("Wrong branch adapter, data or ancestry")
    net = b.Adapter()
    net.load_state_dict(state["state"], strict=True)
    return b.frozen(project, side), [net.cuda().eval().requires_grad_(False)]


def interventions(data, choice, models):
    ref = u.at(data["pair"], choice)
    log = []
    waves = b.predict(data, choice, models, log)[0]
    # Retrieve single-arm updates before adding the reference to avoid cancellation.
    both = [b.role(data, k, *models)[1] for k in (0, 1)]
    d_solo, g_solo = d.select_role(tuple(both), choice).unbind(2)
    swaps = []
    for j in (1, 0):
        update = b.combine(torch.stack((d_solo[:, j], g_solo[:, 1-j]), 1), ref).sum(1)
        swaps.append(ref+update.flatten(-2))
    active = u.at(data["allow"], choice)
    target = b.DOSE*r.rms(h.window(ref))*active[:, None, None]
    error = (r.rms(h.window(torch.stack(swaps, 1)-ref[:, None]))-target[:, None]).abs().amax()
    if error > 1.e-6:
        raise ValueError("Different swap energy")
    return torch.cat((waves[:, :, :9].flatten(1, 2), torch.stack(swaps, 1)), 1), max(float(error), float(log[0][1].max()))


def compare(control, hits, side):
    fixed = dict(native=control[..., 0 if side == "wisig" else 1], pawr=control[..., 2], reference=control[..., 3])
    table = dict(zip(NAMES, hits.unbind(-1), strict=True))
    old, new, ref = table["v17_full"], table["v21_full"], fixed["reference"]
    result = dict(rows=ref.numel(), controls={k: int(z.sum()) for k, z in fixed.items()}, methods={})
    for key in ("v17_full", "v21_full", "bend_d", "bend_g"):
        hit = table[key]
        result["methods"][key] = dict(count=int(hit.sum()), v17=contrast(hit, old),
            **{k: contrast(hit, other) for k, other in fixed.items()})
    for model in ("v17", "v21"):
        hit = table[model+"_full"]
        for kind, labels in (("natural", ("natural_d", "natural_g")), ("matched", ("matched_d", "matched_g")),
                             ("refit", ("refit_d", "refit_g")), ("whole", ("endpoint_g", "endpoint_d"))):
            result["methods"][model+"_full"][kind] = [contrast(hit, table[model+"_"+k]) for k in labels]
    left, right = table["bend_d"], table["bend_g"]
    result["increment"] = dict(d=contrast(new, right), g=contrast(new, left))
    result["damage"] = dict(before=int((ref & ~old).sum()), repaired=int((ref & ~old & new).sum()),
                            introduced=int((ref & old & ~new).sum()), extra=int((~ref & ~old & new).sum()),
                            lost=int((~ref & old & ~new).sum()))
    for name, mask in (("wins", ~old & new), ("losses", old & ~new)):
        result[name] = [int((mask & ((left != old) == x) & ((right != old) == y)).sum())
                        for x, y in ((1, 0), (0, 1), (1, 1), (0, 0))]
    return result


def classify_matches(predictions, original):
    if predictions.ndim != 2 or original.shape != (len(predictions),):
        raise ValueError("Expected packet by action predictions and one clean class per packet")
    return predictions == original[:, None]


def views(project, side, bank, rows):
    prior = h.a.draw_views(project, side, bank, rows, 0, start_draw=18)
    fresh = h.a.draw_views(project, side, bank, rows, 0, start_draw=24)
    clean = next(prior)
    if not torch.equal(next(fresh), clean):
        raise ValueError("Different physical packets")
    yield clean
    yield from prior
    yield from fresh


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
        probes = torch.cat((ref[:, None], tests), 1)
        guesses = torch.empty(probes.shape[:2], device=y.device, dtype=torch.long)
        if enabled.any():
            guesses[enabled] = q.study.classified(reader, probes[enabled], batch, classes).argmax(2)
        if (~enabled).any():
            guesses[~enabled] = reader(y[~enabled]).argmax(1)[:, None]
        outcomes = guesses[:, 1:]
        return torch.cat((fixed, guesses[:, :1]), 1), outcomes, choice, enabled, active, torch.full((len(y),), error, device=y.device)

    fake = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
    trial = block(fake)
    if trial[1].shape != (3, len(NAMES)) or not all(torch.isfinite(x).all() for x in trial):
        raise ValueError("Incomplete no-query probe")
    print(TAG+"_NO_QUERY_PASS", side, flush=True)
    bank, rows = next(iter(h.a.panels(project, side)))
    record = []
    for i, wave in enumerate(views(project, side, bank, rows)):
        if not i:
            original = torch.cat([reader(w.cuda()).argmax(1).cpu() for w in wave.split(batch)])
        chunks = [tuple(t.cpu() for t in block(w.cuda())) for w in wave.split(batch)]
        result = [torch.cat(v) for v in zip(*chunks, strict=True)]
        result[0] = classify_matches(result[0], original)
        result[1] = classify_matches(result[1], original)
        record.append(tuple(result))
        print(TAG+"_VIEW", side, i, len(wave), flush=True)
    fixed, hits, choices, enabled, active, error = [torch.stack(v) for v in zip(*record, strict=True)]
    if hits.shape != (13, 450, len(NAMES)):
        raise ValueError("Unexpected source-U history")
    q.compact.save(out/"interventions.pt", dict(side=side, seed=SEED, parent=PARENT, names=NAMES, dose=b.DOSE,
                   fixed=fixed, hits=hits, choice=choices, enabled=enabled, active=active))
    results = {}
    for label, region in (("clean", slice(1)), ("prior", slice(1, 7)), ("redraw", slice(7, 13))):
        results[label] = compare(fixed[region], hits[region], side)
        results[label].update(active=int(active[region].sum()), dose_error=float(error[region].amax()),
                              references=torch.bincount(choices[region].flatten(), minlength=2).tolist())
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, seed=SEED, parent=PARENT, train=0,
        hold=[450], primary="v21_full", archive_seed=h.a.SEED, additional_draws=[24, 25, 26], prior_draws=[18, 19, 20],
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
