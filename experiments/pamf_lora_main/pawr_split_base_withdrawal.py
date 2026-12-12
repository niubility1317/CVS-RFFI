"""Frozen replay of two selected no-base variants, with separate original and new channel draws."""
import argparse
import time
from pathlib import Path

import torch

from . import pawr_split_orthogonal_dose as orth

d = orth.d
a, u, q = d.a, d.u, d.q
TAG = "PAWR_BASE_WITHDRAWAL"
PARENTS = {
    "time_conditional": ("20261212-phase1-pawr-dose-equations-lora-wisig-s2026122223-r01",
                         "27fae2a7dfcde9522956a3cef81823cf03e8c4e9", d.TimeBand, "conditional"),
    "moment_independent": ("20261212-phase1-pawr-orthogonal-dose-lora-wisig-s2026122233-r01",
                           "4f6fd79dce00a945468c1deb5bf7375ca94359c7", orth.PhaseEnvelope, "independent"),
}
ACTIONS = ("full", "natural_d", "natural_g", "matched_d", "matched_g", "refit_d", "refit_g",
           "endpoint_d", "endpoint_g", "phase_only", "no_phase", "only_d", "only_g", "reference", "plus_base")


def load(project, side, spec):
    name, commit, profile, mode = spec
    folder = project / "runs" / name
    if (folder / "CODE_COMMIT").read_text().strip() != commit:
        raise ValueError("Unmatched dose estimate lineage")
    ck = torch.load(folder / side / "dose.pt", map_location="cpu", weights_only=True)
    if (ck["side"], ck["seed"], ck["parent"], ck["steps"], ck["train"], tuple(ck["arms"])) != (
            side, d.SEED, d.PARENT, d.STEPS, 1800, d.ARMS):
        raise ValueError("Unexpected side, waveform role or seed")
    if (profile is d.TimeBand and "control" in ck) or (profile is orth.PhaseEnvelope and ck["control"] != profile.control):
        raise ValueError("Wrong waveform family")
    heads = profile.load(project, side)
    nets = []
    if len(ck["models"]) != 4 or any(len(row) != 3 for row in ck["models"]):
        raise ValueError("Incomplete dose model")
    for states in ck["models"]:
        slot = []
        for i, state in enumerate(states):
            m = d.c.Estimator(ck["width"] + int(i == 2), 1)
            m.load_state_dict(state, strict=True)
            slot.append(m.eval().requires_grad_(False).cuda())
        nets.append(slot)
    return profile, heads, nets, d.MODES.index(mode)


def correction(states, ref, axis, frame, weights, setting):
    profile, heads, nets, slot = setting
    atoms, width, _ = profile.features(states, ref, axis, frame, weights, heads)
    x = d.evidence(states, ref, atoms, width)
    gram = d.moments(atoms)
    est = d.estimate(x, nets)
    result = []
    for drop in (None, 1, 2):
        dose, limit = d.doses(x, gram, nets, est, drop)
        components = d.render(atoms, width, dose, limit)[0][:, slot]
        # The base can still influence learned coefficients and the cap. Remove its waveform alone.
        # Use the same summation as the registered no_base action.
        value = components.sum(2) - components[:, :, 0]
        if drop is None:
            original = components
        result.append(value)
    return original, torch.stack(result, 1)


def interventions(parts, estimates, endpoints, ref):
    _, time_part, gain_part, phase = parts.unbind(2)
    full, refit_d, refit_g = estimates.unbind(1)
    natural_d, natural_g = full - time_part, full - gain_part
    equal_d, miss_d = d.matched(natural_d, full)
    equal_g, miss_g = d.matched(natural_g, full)
    core = torch.stack((full, natural_d, natural_g, equal_d, equal_g, refit_d, refit_g), 1)
    rest = torch.stack((phase, full-phase, time_part, gain_part, torch.zeros_like(full), parts.sum(2)), 1)
    waves = torch.cat((ref[:, None] + core.flatten(-2), torch.stack(endpoints, 1),
                       ref[:, None] + rest.flatten(-2)), 1)
    energy = d.magnitude(torch.stack((full, time_part, gain_part, phase), 1).flatten(-2))
    energy = energy / d.rms(ref)[:, None].clamp_min(1e-8)
    if not torch.isfinite(waves).all() or not torch.isfinite(energy).all():
        raise ValueError("Invalid reconstructed packets")
    return waves, torch.stack((miss_d, miss_g), 1), energy


def predict(data, idx, frame, weights, setting):
    by_role, endpoints = [], []
    for k in (0, 1):
        ref = data["pair"][:, k]
        axis = d.window(data["menu"][:, k, 2]-ref)
        parts, steps = correction(data["t"], ref, axis, frame, weights, setting)
        by_role.append((parts, steps))
        # [full, without D, without G]. The D-only endpoint uses without G; G uses without D.
        endpoints.append(ref + steps[:, 2-k].flatten(-2))
    parts, steps = [d.select_role(v, idx) for v in zip(*by_role, strict=True)]
    return interventions(parts, steps, endpoints, u.at(data["pair"], idx))


def summary(panes, side):
    base, choices, idx, eligible, active, missing, energy = [
        torch.stack(g) for g in zip(*panes, strict=True)]
    baseline = dict(zip(("d", "g", "pawr", "center"), base.unbind(2), strict=True))
    baseline["native"] = baseline["d" if side == "wisig" else "g"]
    controls = {k: baseline[k] for k in ("native", "pawr", "center")}
    result = dict(rows=idx.numel(), physical=idx.shape[1], active=int(active.sum()), low=int((~eligible).sum()),
                  usage=torch.bincount(idx.flatten(), minlength=2).tolist(),
                  controls={k: int(v.sum()) for k, v in controls.items()}, methods={})
    for j, label in enumerate(PARENTS):
        options = dict(zip(ACTIONS, choices[:, :, j].unbind(-1), strict=True))
        full = options["full"]
        table = {k: dict(count=int(v.sum()), **{n: a.compare(v, c) for n, c in controls.items()})
                 for k, v in options.items()}
        arms = {}
        for key, columns in (("natural", ("natural_d", "natural_g")), ("matched", ("matched_d", "matched_g")),
                             ("recompute", ("refit_d", "refit_g")), ("whole", ("endpoint_g", "endpoint_d"))):
            arms[key] = [a.compare(full, options[k]) for k in columns]
        e = energy[:, :, j][active]
        result["methods"][label] = dict(
            variants=table, **arms, dose=e.double().sum(0).tolist(), used=(e > 1e-7).sum(0).tolist(),
            missing=missing[:, :, j][active].sum(0).tolist(),
            new=int((full & ~controls["native"] & ~controls["pawr"]).sum()),
            exclusive=int((full & ~options["phase_only"] & ~options["natural_d"] & ~options["natural_g"]).sum()),
            exclusive_lost=int((~full & options["phase_only"] & options["natural_d"] & options["natural_g"]).sum()),
            both_ends_wrong=int((full & ~options["endpoint_d"] & ~options["endpoint_g"]).sum()),
            both_ends_right=int((~full & options["endpoint_d"] & options["endpoint_g"]).sum()),
            phase=a.compare(full, options["no_phase"]), base_removed=a.compare(full, options["plus_base"]))
    return result


def signals(project, side, bank, rows, i):
    loc = project / "runs" / PARENTS["time_conditional"][0] / side / f"views-{i}.pt"
    source = torch.load(loc, map_location="cpu", weights_only=True)
    ids = torch.as_tensor(bank["physical_u_rows"][rows].tolist())
    if (source["side"], source["group"], source["seed"]) != (side, i, a.SEED) or not torch.equal(source["ids"], ids):
        raise ValueError("Different physical group in replay")
    x = source["signals"]
    if x.shape[:2] != (7, len(rows)) or not torch.equal(x[0], bank["clean"][rows.tolist()]):
        raise ValueError("Different clean or partial archive")
    yield from x
    new = a.draw_views(project, side, bank, rows, i, start_draw=3)
    if not torch.equal(next(new), x[0]):
        raise ValueError("New redraw does not use the same physical records")
    for b, wave in enumerate(new):
        if torch.equal(wave, x[b+1]):
            raise ValueError("Repeated the archived signal")
        yield wave


@torch.no_grad()
def run(project, side, out):
    started = time.perf_counter()
    stack, gates = u.study.load(project, side)
    gate = gates[2]
    u.smoke(side, stack, gate)
    frame = d.old.p.s.parent_models(project, side)
    weights = d.t.locked(project, side)
    risk = d.z.frozen_risk(project, side)
    gate2 = d.pc.load_gate(project, side)
    parent = d.f.load_parent(project, side)
    models = d.old.p.comparator(project, side)
    settings = [load(project, side, spec) for spec in PARENTS.values()]
    reader = q.dual.identity.reader(project, side)
    control = q.compact.teacher(project, side)
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    batch = 48 if side == "wisig" else 24

    def block(y):
        data = d.r.grid(y, stack, gate, parent, frame)
        idx = d.old.routes(data, models, risk)[:, d.old.ROUTES.index(d.old.PRIMARY)]
        alt = d.pc.shifted_reference(data, idx, gate2)
        waves, missing, energy = [torch.stack(v, 1) for v in zip(
            *(predict(data, alt, frame, weights, h) for h in settings), strict=True)]
        base = q.compact.forward(*control, y)
        fixed = q.study.classified(reader, torch.cat((data["raw"], base[:, None]), 1), batch, classes).argmax(2)
        center = u.at(data["menu"][:, :, 2], alt)
        enabled = data["eligible"]
        extra = torch.cat((center[:, None], waves.flatten(1, 2)), 1)
        preds = torch.empty(extra.shape[:2], dtype=fixed.dtype, device=y.device)
        if enabled.any():
            preds[enabled] = q.study.classified(reader, extra[enabled], batch, classes).argmax(2)
        if (~enabled).any():
            preds[~enabled] = reader(y[~enabled]).argmax(1)[:, None]
        choices = preds[:, 1:].unflatten(1, (len(settings), len(ACTIONS)))
        return torch.cat((fixed, preds[:, :1]), 1), choices, alt, enabled, u.at(data["allow"], alt), missing, energy

    torch.manual_seed(2026122243)
    block(torch.randn(4, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda"))
    print(TAG+"_NO_QUERY_PASS", side, flush=True)
    groups = a.panels(project, side)
    summaries = []
    for i, (bank, rows) in enumerate(groups):
        panes = []
        for v, signals0 in enumerate(signals(project, side, bank, rows, i)):
            if v == 0:
                original = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in signals0.split(batch)])
            chunks = [tuple(k.cpu() for k in block(x.cuda())) for x in signals0.split(batch)]
            joined = [torch.cat(col).cpu() for col in zip(*chunks, strict=True)]
            joined[0] = joined[0] == original[:, None]
            joined[1] = joined[1] == original[:, None, None]
            panes.append(tuple(joined))
            print(TAG+"_VIEW", side, i, v, len(rows), flush=True)
        if len(panes) != 13:
            raise ValueError("Incomplete repeated draws")
        views = {"clean": panes[:1]}
        for key, start in (("archive", 1), ("redraw", 7)):
            views[key] = panes[start:start+6]
            for j in range(3):
                views[f"{key}_{j+1}"] = panes[start+2*j:start+2*j+2]
            for j, sector in enumerate(("suburban", "urban")):
                views[f"{key}_{sector}"] = panes[start+j:start+6:2]
        record = dict(group=i, results={key: summary(parts, side) for key, parts in views.items()})
        q.compact.save(out / f"effects-{i}.pt", dict(side=side, group=i, panels=panes, actions=ACTIONS))
        q.dual.bench.write_json(out / f"group-{i}.json", record)
        summaries.append(record)
    q.dual.bench.write_json(out / "source-u.json", dict(
        side=side, parents={key: spec[0] for key, spec in PARENTS.items()}, hold=[450]*len(groups),
        primary="time_conditional", operators={key: spec[3] for key, spec in PARENTS.items()},
        seed=a.SEED, additional_draws=[3, 4, 5], training_steps=0, panels=summaries,
        elapsed_seconds=time.perf_counter()-started, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("scan",))
    ap.add_argument("side", choices=("wisig", "lora"))
    ap.add_argument("project", type=Path)
    ap.add_argument("run", type=Path)
    cfg = ap.parse_args()
    destination = cfg.run / cfg.side
    if any(destination.glob("*.pt")) or any(destination.glob("*.json")):
        raise FileExistsError("Existing replay output")
    run(cfg.project, cfg.side, destination)
    print(TAG+"_U_COMPLETE", cfg.side, flush=True)
