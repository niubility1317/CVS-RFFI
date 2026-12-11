"""Learn native updates in both endpoint and common-reference IQ coordinates."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from . import pawr_split_anchored_turn as turn
from . import pawr_split_paired_geometry as geo


component, route, mix, native, q = turn.component, turn.route, turn.mix, turn.native, turn.q
DOSE, RATES = geo.DOSE, geo.RATES
SEED, STEPS, LR = 2026121793, 750, .00022
PARENT = "20261212-phase1-pawr-paired-geometry-lora-wisig-s2026121783-r01"
OPTIONS = ("split", "paired", "adjoint_a", "adjoint_b", "inverse_a", "direct_a", "direct_b",
           "delay_a", "delay_b", "fir_a", "fir_b", "relative_a", "trained_delay_a", "trained_delay_b",
           "trained_fir_a", "trained_fir_b", "observed")
UPGRADES = tuple(zip(OPTIONS[12:16], ("delay_a", "delay_b", "fir_a", "fir_b"), strict=True))
AUDIT = ("native", "direct", "adjoint", "inverse", "delay", "fir", "relative")
COMPONENTS = ("dura_early", "gain_early", "dura_late", "gain_late")


def endpoint_map(delta, before, reference, width, method):
    """Apply a linearized same-packet coordinate map fitted on excluded windows."""
    if method == "direct":
        return delta
    b, k, n = before.shape
    start = before.flatten(0, 1)
    edit = delta.flatten(0, 1)
    final = reference[:, None].expand(-1, k, -1).reshape(b*k, n)
    if method == "delay":
        mapped = component.align(edit[:, None], start, final, width).squeeze(1).flatten(-2)
    elif method == "fir":
        with torch.no_grad():
            h, _, _ = q.cg.cross.crossfit(final, start, width)
            identity = q.eq.power(final - start) <= 1e-12 * q.eq.power(final).clamp_min(1e-8)
        mapped = torch.where(identity[:, None], edit, geo.receive_forward(edit, h))
    elif method == "relative":
        level = q.eq.power(start).clamp_min(1e-8).sqrt()
        mapped = q.stage.relative_stage(final, start, start + edit, width, level).flatten(-2)
    else:
        raise ValueError(f"Unknown endpoint coordinate map {method}")
    return mapped.reshape(b, k, -1)


def transport_loss(y, first, final, target, base_first, base_final, clean, *, early, side, reference, method):
    total = .35 * geo.paired_loss(y, first, final, target, base_first, base_final, clean, early=early, side=side)
    width = 32 if side == "wisig" else 128
    y, first, final, target, base_first, base_final, reference = (v.reshape(len(y), -1) for v in
        (y, first, final, target, base_first, base_final, reference))
    target, quality = mix.local.align_pair(target, reference, width)
    window_rms = q.eq.power(y.unflatten(-1, (-1, width))).clamp_min(1e-7).sqrt()
    center = reference.unflatten(-1, (-1, width)) / window_rms[..., None]
    want = target / window_rms[..., None]
    useful = ((quality - .25) / .60).clamp(0., 1.) * (~clean[:, None])
    terms = ((base_first, first, .60), (base_final, final, .40)) if early else ((base_final, final, 1.),)
    for before, after, weight in terms:
        moved = endpoint_map((after-before)[:, None], before[:, None], reference, width, method).squeeze(1)
        direction = component.local_unit(moved.unflatten(-1, (-1, width)) / window_rms[..., None], .016)
        wave = (-2. * mix.correlations(direction, want-center) + DOSE*q.eq.power(direction)).clamp(-3., 3.)
        shape = geo.signature(center + DOSE*direction)
        sig = geo.signature(want)
        lag, spectrum = ((new - old).abs().square().mean(-1) for new, old in zip(shape, sig, strict=True))
        error = wave + .10*(lag + .65*spectrum)/DOSE
        total += weight * (error*useful).sum()/useful.sum().clamp_min(1.)
    return total


def trace_edits(traces):
    final, middle = traces
    base = torch.cat((middle[:, 0], final[:, 0]), 1)
    delta = torch.cat((middle[:, 1]-middle[:, 0], final[:, 2]-final[:, 0]), 1)
    return base, delta


def pair_moves(delta, width):
    early, late = delta.unflatten(-1, (-1, width)).split(2, 1)
    return turn.pair_roles(early, late)


def common_reference(y, paths, selector):
    end, middle = paths(y)
    ids = q.study.parent_index(y, end, middle, selector)
    return end[torch.arange(len(y), device=y.device), ids]


@torch.no_grad()
def observe(y, modules, state, paired):
    reference, parent, delay, fir = native.trace_variants(state[0], y, modules)
    end, middle = reference
    refs, menu, _, _, windows, a, clean = q.observe(y, lambda _: (end[:, 0], middle[:, 0]), *state[1:])
    ref = refs[:, 1]
    width = ref.shape[-1] // windows.shape[-1]
    split = (menu[:, (2, 0, 1)] - ref[:, None]).unflatten(-1, (-1, width))
    (old, _), (new, usable) = mix.stage_basis(y, ref, end, middle, width)
    f, g, h0, grad, _ = mix.features(y, ref, new, usable)
    complex_mix, _ = mix.branch_proposals(old, new, (f, g, h0, grad), paired)
    h, residual, _ = q.cg.cross.crossfit(y, ref, width)
    base, delta = trace_edits(parent)
    b, k, n = delta.shape
    move_adj = q.cg.cross.adjoint(delta.flatten(0, 1), h.repeat_interleave(k, 0)).reshape(b, k, n)
    move_inv = geo.inverse_transport(delta, h)
    moved = {name: endpoint_map(delta, base, ref, width, name) for name in ("delay", "fir", "relative")}
    fit_delay, fit_fir = (endpoint_map(change, stage, ref, width, kind)
                          for (stage, change), kind in zip(map(trace_edits, (delay, fir)), ("delay", "fir"), strict=True))
    raw_a, raw_b = pair_moves(delta, width)
    adj_a, adj_b = pair_moves(move_adj, width)
    inv_a, _ = pair_moves(move_inv, width)
    lag_a, lag_b = pair_moves(moved["delay"], width)
    fir_a, fir_b = pair_moves(moved["fir"], width)
    rel_a, _ = pair_moves(moved["relative"], width)
    learn_lag_a, learn_lag_b = pair_moves(fit_delay, width)
    learn_fir_a, learn_fir_b = pair_moves(fit_fir, width)
    proposals = (split, complex_mix[:, (3, 4, 5)], adj_a, adj_b, inv_a, raw_a, raw_b, lag_a, lag_b,
                 fir_a, fir_b, rel_a, learn_lag_a, learn_lag_b, learn_fir_a, learn_fir_b)
    # Each proposal can be selected from IQ residual evidence at the same actual dose.
    observed = turn.local_turn(y, torch.stack(proposals, 1), h, residual)
    controls = [v for name, ancestor in UPGRADES
                for v in turn.component_controls(proposals[OPTIONS.index(ancestor)], proposals[OPTIONS.index(name)])]
    control_arms = tuple(v[:, None].expand(-1, 3, -1, -1) for v in controls)
    waves, support, _ = component.render(y, ref, torch.stack((*proposals, observed, *control_arms), 1), windows)
    audit = (base, delta, (delta, move_adj, move_inv, moved["delay"], moved["fir"], moved["relative"]))
    return refs, waves[:, :len(OPTIONS)], waves[:, len(OPTIONS):, 0], support, a[:, 1], clean, audit


@torch.no_grad()
def alignment_audit(y, ref, clean, support, write, audit):
    """Score geometry before and after each map at the same component and window."""
    base, delta, maps = audit
    b, k, n = delta.shape
    width = n // support.shape[1]
    target = clean[:, None].expand(-1, k, -1).flatten(0, 1)
    native_target, native_quality = mix.local.align_pair(target, base.flatten(0, 1), width)
    ref_target, ref_quality = mix.local.align_pair(clean, ref, width)
    valid = support[:, None] & write[:, None, None] & (ref_quality[:, None] >= .45)
    valid = valid & (native_quality.unflatten(0, (b, k)) >= .45)
    all_moves = torch.stack((delta, *maps), 1).unflatten(-1, (-1, width))
    valid = valid & (q.eq.power(all_moves) > 1e-14).all(1)
    scale = q.eq.power(y.unflatten(-1, (-1, width))).clamp_min(1e-6).sqrt()
    centers = torch.cat((base[:, None], ref[:, None, None].expand(-1, len(maps), k, -1)), 1)
    centers = centers.unflatten(-1, (-1, width)) / scale[:, None, None, :, None]
    expected = torch.cat((native_target.unflatten(0, (b, k))[:, None],
                          ref_target[:, None, None].expand(-1, len(maps), k, -1, -1)), 1)
    expected = expected / scale[:, None, None, :, None]
    correction = DOSE * q.eq.unit_direction(all_moves)
    utility = 2. * mix.correlations(correction, expected - centers) - q.eq.power(correction)
    utility = utility.masked_fill(~valid[:, None], 0.)
    return valid.sum((0, 2)).cpu(), utility.sum((0, 3)).double().cpu(), (utility > 0).sum((0, 3)).cpu()


def summarize(pane, threshold, clean_cut):
    hit, s, a, raw_evidence = pane
    raw, ref, official, fixed = hit[:, :4].T
    boundary = 4 + 3*len(OPTIONS)
    both, dura, gain = hit[:, 4:boundary].unflatten(1, (len(OPTIONS), 3)).unbind(2)
    controls = hit[:, boundary:]
    eligible = s.any(1)
    every = torch.ones_like(eligible)
    old = both[:, :5].any(1)
    new = both[:, 5:-1].any(1) & ~old
    exclusive = new & ~(dura.any(1) | gain.any(1) | controls.any(1))
    restored = torch.where(raw_evidence >= clean_cut, raw, ref)
    compare = q.ratio.residual.fixed.robust.compare
    output = dict(rows=len(hit), native=int(official.sum()), pawr=int(fixed.sum()), ref=int(ref.sum()),
                  support=int(eligible.sum()), windows=int(s.sum()), coverage={})
    for i, rate in enumerate(RATES):
        page = output["coverage"][str(rate)] = {}
        for mode, write in (("fixed", eligible & (a > threshold[i])),
                            ("matched", q.stage.ranked_write(eligible, a, rate))):
            detail = page[mode] = dict(writes=int(write.sum()), previous=int((write & ~ref & old).sum()),
                novel=int((write & ~ref & new).sum()), exclusive=int((write & ~ref & exclusive).sum()),
                vs_split=int((write & ~both[:, 0] & both.any(1)).sum()), options={}, replacements={})
            for j, name in enumerate(OPTIONS):
                result = torch.where(write, both[:, j], restored)
                detail["options"][name] = dict(vs_native=compare(result, official, every),
                    vs_pawr=compare(result, fixed, every), vs_split=compare(both[:, j], both[:, 0], write),
                    vs_dura=compare(both[:, j], dura[:, j], write), vs_gain=compare(both[:, j], gain[:, j], write))
            for j, (name, ancestor) in enumerate(UPGRADES):
                fresh = both[:, OPTIONS.index(name)]
                detail["replacements"][name] = dict(both=compare(fresh, both[:, OPTIONS.index(ancestor)], write),
                    dura=compare(fresh, controls[:, 2*j], write), gain=compare(fresh, controls[:, 2*j+1], write))
    return output


@torch.no_grad()
def evaluate(project, side, modules, state, paired, reader, bank, rows, batch, threshold, clean_cut):
    clean = bank["clean"][rows.tolist()]
    pseudo = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
    pa, amp, dose, limit = q.compact.teacher(project, side)
    results = []
    for view, packets in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        blocks, maps, geometry = [], [], []
        for i in range(0, len(rows), batch):
            y = packets[i:i+batch].cuda()
            refs, wave, control, support, a, raw, audit = observe(y, modules, state, paired)
            baseline = refs[:, 2 if side == "wisig" else 3]
            fixed = q.compact.forward(pa, amp, dose, limit, y)
            iq = torch.cat((torch.stack((y, refs[:, 1], baseline, fixed), 1), wave.flatten(1, 2), control), 1)
            predicted = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side]).argmax(2).cpu()
            blocks.append((predicted == pseudo[i:i+len(y), None], support.cpu(), a.cpu(), raw.cpu()))
            if view:
                target = clean[i:i+len(y)].cuda()
                write = a > threshold[-1].item()
                maps.append(alignment_audit(y, refs[:, 1], target, support, write, audit))
                geometry.append(geo.geometry(y, refs[:, 1], wave, target, support, write))
        record = summarize(tuple(torch.cat(v) for v in zip(*blocks, strict=True)), threshold, clean_cut)
        if maps:
            n, gain, better = (torch.stack(t).sum(0).tolist() for t in zip(*maps, strict=True))
            record["coordinates"] = dict(windows=n, improvement=gain, improved=better)
            record["geometry"] = dict(windows=sum(t[0] for t in geometry),
                axes=("waveform", "lag", "spectrum"), sums=torch.stack([t[1] for t in geometry]).sum(0).tolist())
        results.append(record)
        print("PAWR_ENDPOINT_TRANSPORT_U_VIEW", side, view, len(rows), flush=True)
    return results


def source_roles(project, side):
    excluded = tuple(((450, 450), s) for s in (mix.local.SEED, mix.SEED, route.SEED, component.SEED, turn.SEED, geo.SEED))
    bank, fit, _, held, panels = native.partition_roles(project, side, hold_seed=SEED,
                                                       additional_exclusions=excluded)
    train = fit[np.random.default_rng(native.SEED).permutation(len(fit))[:900]]
    return bank, train, held, panels


def load_parent(project, side, threshold, clean_cut):
    saved = torch.load(project/"runs"/PARENT/side/"paired-geometry.pt", map_location="cpu", weights_only=True)
    if (saved["side"] != side or saved["dose"] != DOSE or tuple(saved["options"]) != geo.OPTIONS or
            not torch.equal(saved["threshold"], threshold) or not torch.equal(saved["clean_cut"], clean_cut)):
        raise ValueError("Mismatched frozen paired-geometry comparison")
    context = geo.adapters(True)
    context.load_state_dict(saved["contextual"], strict=True)
    return context.cuda().eval().requires_grad_(False)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    reference, paired, threshold, clean_cut = route.parent_models(project, side)
    parent = load_parent(project, side, threshold, clean_cut)
    trained = {k:deepcopy(parent).train().requires_grad_(True) for k in ("delay", "fir")}
    modules = (reference, parent, *trained.values())
    choose_ref = partial(common_reference, paths=paths, selector=selector)
    with torch.no_grad():
        y = torch.randn(2, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        refs, waves, control, support, *_, audit = observe(y, modules, state, paired)
        torch.testing.assert_close(choose_ref(y), refs[:, 1], atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(waves[:, 12:16], waves[:, (7, 8, 9, 10)], atol=3e-6, rtol=3e-5)
        n, effect, _ = alignment_audit(y, refs[:, 1], y, support, support.any(1), audit)
        if control.shape != (2, 8, y.shape[-1]) or n.shape != (4,) or not bool(effect.isfinite().all()):
            raise ValueError("Unexpected no-query endpoint counterfactuals")
    print("PAWR_ENDPOINT_TRANSPORT_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    bank, train, held, panels = source_roles(project, side)
    cache = native.fit_cache(project, side, paths, bank, train, batch, reference=choose_ref)
    losses = {}
    for method, model in trained.items():
        objective = partial(transport_loss, method=method)
        losses[method] = native.train(paths, model, cache, side, objective=objective, steps=STEPS,
                                      seed=SEED, lr=LR, uses_reference=True)
        model.eval().requires_grad_(False)
    del cache
    q.compact.save(out/"endpoint-transport.pt", dict(side=side, parent=PARENT, dose=DOSE, options=OPTIONS,
        delay=trained["delay"].state_dict(), fir=trained["fir"].state_dict(), threshold=threshold, clean_cut=clean_cut))
    panels_data = [evaluate(project, side, modules, state, paired, reader, held, ids, batch, threshold, clean_cut)
                   for ids in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, dose=DOSE, fit=len(train), hold=[len(ids) for ids in panels],
        options=OPTIONS, audit=AUDIT, components=COMPONENTS, losses=losses, panels=panels_data,
        elapsed_seconds=time.perf_counter()-start, claim="Own-side source U only. No assessment on LoRa reserve or target."))
    print("PAWR_ENDPOINT_TRANSPORT_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("scan",))
    parser.add_argument("side", choices=("wisig", "lora"))
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = args.run/args.side
    if (out/"endpoint-transport.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Endpoint transport artifact already exists")
    run(args.project, args.side, out, 20 if args.side == "wisig" else 6)
