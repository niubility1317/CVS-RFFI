"""Cross frozen same-domain arm updates while holding branch and joint window doses fixed."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_carrier_frames as c
from .pawr_split_adapter_swap import classify_matches, contrast

h, d, q, u, r = c.h, c.d, c.q, c.u, c.r
SEED = 2026122383
TAG = "PAWR_CROSSED_FRAMES"
PARENT = "20261213-phase1-pawr-carrier-frames-lora-wisig-s2026122363-r01"
COMMIT = "a37e2b8ef6452ad5dfb781fc5a7319322d570337"
FAMILIES = ("17", "25", "26", "27")
PAIRS = tuple(f"D{x}_G{y}" for x in FAMILIES for y in FAMILIES)
NAMES = tuple(f"{key}_{k}" for key in PAIRS for k in ("full", "dropD", "dropG"))
NAMES += tuple(f"{k}_{arm}{i}" for k in ("solo", "endpoint") for i in FAMILIES for arm in "DG")
NAMES += tuple(f"original{i}" for i in FAMILIES[1:])


def restore(project, side):
    folder = project/"runs"/PARENT
    if (folder/"CODE_COMMIT").read_text().strip() != COMMIT:
        raise ValueError("Different spectral parent")
    models = []
    for mode in c.VARIANTS[1:]:
        record = torch.load(folder/side/f"{mode}.pt", weights_only=True, map_location="cpu")
        if (record["side"], record["mode"], record["train"], record["seed"], record["steps"]) != (
                side, mode, 1800, c.SEED, c.STEPS):
            raise ValueError("Mismatched model fit or side")
        net = c.SpectralPair(mode)
        net.load_state_dict(record["state"], strict=True)
        models.append(net.cuda().eval().requires_grad_(False))
    return c.b.frozen(project, side), models


def interventions(data, choice, models):
    pair = data["pair"]
    ref = u.at(pair, choice)
    active = u.at(data["allow"], choice)
    both = [c.role(data, k, models) for k in (0, 1)]
    parts, solo = [d.select_role(tuple(z), choice) for z in zip(*both, strict=True)][:2]
    # Normalize each branch independently before combining. Keep V17 exactly as recorded.
    left = solo[:, :, 0].repeat_interleave(4, 1)
    right = solo[:, :, 1].repeat(1, 4, 1, 1)
    target = c.DOSE*r.rms(h.window(ref))*active[:, None, None]
    factor = target[:, None]/r.rms(left+right)
    left, right = left*factor, right*factor
    left[:, 0], right[:, 0] = parts[:, 0, 0], parts[:, 0, 1]
    joint = left+right
    check = torch.cat((joint, solo.flatten(1, 2)), 1)
    error = (r.rms(check)-target[:, None]).abs().amax()
    if error > 1.e-6:
        raise ValueError("Different joint or isolated dose")
    natural = torch.stack((joint, right, left), 2).flatten(1, 2)
    own = torch.stack((both[0][1][:, :, 0], both[1][1][:, :, 1]), 2).flatten(-2)
    endpoints = (pair[:, None]+own).flatten(1, 2)
    keep = torch.cat((natural, solo.flatten(1, 2)), 1).flatten(-2)
    originals = parts[:, 1:].sum(2).flatten(-2)
    return torch.cat((ref[:, None]+keep, endpoints, ref[:, None]+originals), 1), float(error)


def compare(fixed, hits, side):
    waves = dict(zip(NAMES, hits.unbind(-1), strict=True))
    controls = dict(native=fixed[..., 0 if side == "wisig" else 1], pawr=fixed[..., 2],
                    reference=fixed[..., 3], v17=waves["D17_G17_full"])
    out = dict(rows=fixed[..., 0].numel(), controls={k: int(z.sum()) for k, z in controls.items()}, methods={})
    for key in PAIRS:
        a, b = key.split("_")
        hit = waves[key+"_full"]
        score = {k: contrast(hit, base) for k, base in controls.items()}
        score["count"] = int(hit.sum())
        score["both_missed"] = int((hit & ~controls["native"] & ~controls["pawr"]).sum())
        score["both_hurt"] = int((~hit & controls["native"] & controls["pawr"]).sum())
        for field, cols in (("natural", (key+"_dropD", key+"_dropG")),
                            ("matched", ("solo_"+b, "solo_"+a)),
                            ("whole", ("endpoint_"+b, "endpoint_"+a)),
                            ("upgrades", ("D17_"+b+"_full", a+"_G17_full"))):
            score[field] = [contrast(hit, waves[k]) for k in cols]
        out["methods"][key] = score
    out["originals"] = {n: int(waves["original"+n].sum()) for n in FAMILIES[1:]}
    return out


def views(project, side, bank, rows):
    prior = h.a.draw_views(project, side, bank, rows, 0, start_draw=18)
    fresh = h.a.draw_views(project, side, bank, rows, 0, start_draw=30)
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
    q.compact.save(out/"interventions.pt", dict(side=side, seed=SEED, parent=PARENT, names=NAMES, dose=c.DOSE,
                   fixed=fixed, hits=hits, choice=choices, enabled=enabled, active=active))
    results = {}
    for label, region in (("clean", slice(1)), ("prior", slice(1, 7)), ("redraw", slice(7, 13))):
        results[label] = compare(fixed[region], hits[region], side)
        results[label].update(active=int(active[region].sum()), dose_error=float(error[region].amax()),
                              references=torch.bincount(choices[region].flatten(), minlength=2).tolist())
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, seed=SEED, parent=PARENT, train=0,
        hold=[450], primary="all_crosses", archive_seed=h.a.SEED, additional_draws=[30, 31, 32], prior_draws=[18, 19, 20],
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
