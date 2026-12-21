"""Matched PDV4 policy and LCF1 readout compression, per-side source only."""
import copy
import os
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
import packet_diversity_run as p
import pdv_distill as m
from complex_wave import analysis, native_inputs, spectral_inputs, rms
from fit import export, load, policy
from frozen_guide_run import FrozenStudy
from lcf_prune_run import parent, stats, benchmark, old
from panel import PANEL
from pdv_distill import ARMS, BASE, Recovery, config
from predict import decide
from risk_field_run import clip_folds

RUN = "20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01"
ROOT = b.RUNS / RUN
SEED = 2026123129
EPOCHS = 16
STEPS = EPOCHS * 150


def validate_meta(key, side, meta):
    v, field = config(key)
    expected = dict(side=side, key=key, base_variant=v, field=field, parent=p.RUN,
                    guide=old.RUN, U_label_reads=0, target_reads=0, f_updated=False,
                    steps=STEPS if v >= 2 else 0, field_fit=field == "refit")
    if side not in b.SIDES or any(k not in meta or meta[k] != value for k, value in expected.items()):
        raise ValueError("Unexpected deployment, side, freeze or data source")


def source_check(side):
    folder = b.RUNS / p.RUN / side / "PDV4"
    meta = b.read(folder / "frozen.json")
    if (any(meta.get(k) != v for k, v in p.metadata(side, "PDV4").items()) or
            meta["seed"] != SEED or meta["steps"] != 2400 or meta["origin"] != "PDV0"
            or meta["U_label_reads"] or meta["target_reads"] or meta["f_updated"]):
        raise ValueError("Wrong PDV4 provenance")
    net = parent(side)
    frozen = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    actual = net.parent.state_dict()
    if frozen.keys() != actual.keys() or any(not torch.equal(actual[k], frozen[k]) for k in frozen):
        raise ValueError("LCF1 and PDV4 have different base states")
    return net


def context_list(base):
    return nn.ModuleList([base.natural.context, base.hard.context])


def context_targets(curves, x):
    iq = x[None, :, :2048].expand(m.FOLDS, -1, -1)
    return torch.cat([curve(iq) for curve in curves], 2)


def distill(side, original, cut):
    # Each fold sees only its four training receivers. The two heads and the
    # context pair have independent optimizers, but the same physical batch order.
    data = p.bank(side)
    _, _, coverage = p.statistics(data, side, False)
    x, obs, info, _, ref, _, _ = data
    if not torch.all((ref == 0) | (ref == m.joint.CONTROL)):
        raise ValueError("Unknown PDV4 fallback")
    gain = obs[:, list(m.KEEP), 0] - obs[torch.arange(len(x)), ref, 0][:, None]
    heads = [copy.deepcopy(cut.head).requires_grad_(True) for _ in range(2)]
    contexts = copy.deepcopy(context_list(cut)).requires_grad_(True)
    nets = [*heads, contexts]
    opts = [torch.optim.AdamW(net.parameters(), lr=.0003, weight_decay=.001, fused=True)
            for net in nets]
    sched = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00001) for opt in opts]
    curves = context_list(original)
    gen = torch.Generator().manual_seed(SEED)
    step, history = 0, []
    start = time.monotonic()
    for epoch in range(EPOCHS):
        stats_epoch = torch.zeros(6, device="cuda")
        for ix in p.epoch_rows(info, gen, epoch, False):
            batch, fallback, rx, effect = [a[ix].cuda() for a in (x, ref, info[:, 1], gain)]
            with torch.no_grad():
                teacher = m.teacher_scores(original.head, batch, fallback)
                ctx = context_targets(curves, batch)
            student = context_targets(contexts, batch)
            rel = (student-ctx).square().mean(2) / ctx.square().mean(2).clamp_min(.0001)
            losses = [m.decision_loss(net(batch, fallback), teacher, effect, rx, j == 1)
                      for j, net in enumerate(heads)]
            losses.append(m.fold_loss(rel, rx))
            norms = []
            for net, opt, rate, loss in zip(nets, opts, sched, losses, strict=True):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norms.append(clip_folds(net).mean())
                opt.step()
                rate.step()
            values = torch.stack([*losses, *norms]).detach()
            if not values.isfinite().all():
                raise FloatingPointError("Nonfinite source distillation")
            stats_epoch += values
            step += 1
            if step in (1, 10) or step % 300 == 0:
                print("FIT", side, step, values.tolist(), round(time.monotonic()-start, 2), flush=True)
        history.append((stats_epoch/150).tolist())
    if step != STEPS:
        raise ValueError("Incomplete distillation")
    for module in nets:
        module.eval().requires_grad_(False)
    return heads, contexts, dict(seed=SEED, steps=step, coverage=coverage, history=history,
                                 fields=["teacher", "guided", "context", "grad_T", "grad_G", "grad_C"],
                                 seconds=time.monotonic()-start)


def ridge_correction(hidden, error):
    # Fit only the residual from deleting neurons. Centering preserves the DC term.
    h = hidden.double()
    y = error.double()
    mean = h.mean(0)
    centered = h-mean
    gram = centered.T @ centered
    penalty = .001 * gram.diag().mean().clamp_min(1.e-10)
    coef = torch.linalg.solve(gram + penalty * torch.eye(len(mean), device=h.device, dtype=h.dtype),
                               centered.T @ (y-y.mean(0)))
    return coef.T.float(), (y.mean(0)-mean@coef).float()


@torch.no_grad()
def field_fit(side, full, half):
    # Same first expanded source U cohort as the previous LCF1 study.
    ids = old.ids_for(side)
    pairs = [(full.stationary, half.stationary), (full.innovation, half.innovation)]
    samples = [[], []]
    for j in range(8):
        block = old.schedule(True, 0, j)[0]
        bank = old.cache(side, j, ids[j])[block]
        raw, prior = bank["raw"][0]
        # One fixed channel per physical packet, both noises plus clean.
        ix = torch.arange(150)
        slot = 18*ix + (ix+j) % 18
        y = torch.cat((raw[:, slot].flatten(0, 1), bank["x"]))
        a = torch.cat((prior[:, slot].flatten(0, 1), bank["a"]))
        for obs, base in zip(y.split(48), a.split(48), strict=True):
            u, d, signals, _ = native_inputs(obs.cuda(), base.cuda())
            spec = spectral_inputs(analysis(u, full.window), analysis(d, full.window))
            features = [full.spectral(spec).flatten(1),
                        F.adaptive_avg_pool1d(full.temporal(signals), 16).flatten(1)]
            for log, x, (t, s) in zip(samples, features, pairs, strict=True):
                h = s[:2](x)
                log.append((h, t(x)-s[2](h)))
    field = copy.deepcopy(half)
    report = []
    for log, block in zip(samples, (field.stationary, field.innovation), strict=True):
        h, err = [torch.cat(v) for v in zip(*log, strict=True)]
        if len(h) != 3600 or not h.isfinite().all() or not err.isfinite().all():
            raise ValueError("Invalid field cohort")
        w, bias = ridge_correction(h, err)
        block[2].weight.add_(w)
        block[2].bias.add_(bias)
        after = err - F.linear(h, w, bias)
        report.append(dict(rows=len(h), before=float(err.square().mean()), after=float(after.square().mean())))
    print("FIELD_FIT", side, report, flush=True)
    return field, report


def frozen_meta(side, key):
    variant, field = config(key)
    return dict(side=side, key=key, base_variant=variant, field=field,
                parent=p.RUN, guide=old.RUN, U_label_reads=0, target_reads=0,
                f_updated=False, steps=STEPS if variant >= 2 else 0,
                field_fit=field == "refit", seed=SEED, field_seed=old.SEED)


@torch.no_grad()
def smoke(side, source, full, cut, ref, exact, y):
    sample = y[:12]
    z, opt, scores = source.parent.proposals(sample)
    chosen = m.pdv.select(scores, opt[2], "base_fixed")
    actual = full.base.apply_head(full.base.design(full.base.common(sample)))
    if not torch.equal(chosen, actual[1]) or not torch.equal(opt[2], actual[2]):
        raise ValueError("Action mapping changed in control")
    torch.testing.assert_close(actual[0], m.pdv.choose("PDV4", z, opt, scores)[0], atol=1.e-6, rtol=1.e-5)
    result = full(sample)
    torch.testing.assert_close(result, source(sample), atol=1.e-6, rtol=1.e-5)
    for model in (full, cut):
        torch.testing.assert_close(model(sample)[:1], model(sample[:1]), atol=.001, rtol=.001)
        decide(ref, exact(model(sample)), side)
    print("REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)


def fit(side):
    dest = ROOT / side
    dest.mkdir()
    source = source_check(side)
    full = Recovery("LCD0", b.N[side], source).cuda()
    cut = Recovery("LCD1", b.N[side], source).cuda()
    source.cuda()
    ref, exact, _ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    y = b.tensor(np.load(b.source_parent(side) / "R0" / (b.VIEWS[1]+".npy"),
                         mmap_mode="r", allow_pickle=False)[:36, 0])
    smoke(side, source, full, cut, ref, exact, y)
    guard.end_reader(ref)
    heads, contexts, training = distill(side, source.parent, cut.base)
    field, field_log = field_fit(side, full.field, cut.field)
    bases = [full.base, cut.base] + [copy.deepcopy(cut.base) for _ in range(3)]
    for j in (2, 3, 4):
        base = bases[j]
        base.head = heads[int(j != 2)]
        if j == 4:
            base.natural = full.base.natural
            base.hard = full.base.hard
        else:
            base.natural.context, base.hard.context = contexts
    fields = {"full": full.field, "half": cut.field, "refit": field, None: None}
    models = {"PDV4": source.parent, "LCF1": source}
    for key in ARMS:
        v, kind = config(key)
        net = copy.copy(full)
        net._modules = full._modules.copy()
        net.base, net.field = bases[v], fields[kind]
        root = dest / key
        root.mkdir()
        export(root / "final.pt", net)
        b.save(root / "frozen.json", dict(**frozen_meta(side, key), **stats(net),
               file_bytes=(root / "final.pt").stat().st_size))
        models[key] = net
        print("FROZEN", side, key, flush=True)
    b.save(dest / "training.json", dict(**training, field=field_log))
    timing = benchmark(models, y, exact, ref, side)
    guard.end_reader(ref)
    b.save(dest / "cost.json", dict(gpu=torch.cuda.get_device_name(), measurements=timing,
           peak_MiB=torch.cuda.max_memory_allocated()//2**20, warmup=4, quantiles=[50, 95]))
    print("COST_COMPLETE", side, flush=True)


def equal(a, b):
    x, y = a.state_dict(), b.state_dict()
    return x.keys() == y.keys() and all(torch.equal(t, y[k]) for k, t in x.items())


def restore(side):
    # Load every standalone artifact strictly before sharing equal subgraphs.
    bases, fields = [], {}
    for key in ARMS:
        dest = ROOT / side / key
        validate_meta(key, side, b.read(dest / "frozen.json"))
        model = load(dest / "final.pt", Recovery(key, b.N[side]))
        v, kind = config(key)
        if key in BASE:
            if v and not equal(bases[0].parent, model.base.parent):
                raise ValueError("Different SRK1")
            bases.append(model.base)
        else:
            if not equal(bases[v], model.base):
                raise ValueError("Base mismatch")
            if kind in fields and not equal(fields[kind], model.field):
                raise ValueError("Field mismatch")
            fields[kind] = model.field
    for i, j in ((2, 3), (0, 4)):
        if not all(equal(getattr(bases[i], k), getattr(bases[j], k)) for k in ("natural", "hard")):
            raise ValueError("Different curve states")
    return [v.cuda() for v in bases], {k: v.cuda() for k, v in fields.items()}


@torch.no_grad()
def outputs(y, bases, fields):
    common = bases[0].common(y)
    signal, choices = {}, []
    designs = {}
    for i, k in enumerate(BASE):
        group = (0, 1, 2, 2, 0)[i]
        if group not in designs:
            designs[group] = bases[i].design(common)
        signal[k], action, fallback = bases[i].apply_head(designs[group])
        choices.append(torch.stack((action, fallback), 1))
    for k in ARMS[len(BASE):]:
        index, field = config(k)
        signal[k] = fields[field](y, signal[BASE[index]])
    return signal, torch.stack(choices, 1)


@torch.no_grad()
def held(side, bases, fields, reader, exact):
    src = b.source_parent(side) / "R0"
    ids = b.held_ids(side)
    clean = b.tensor(b.roles(side, "U_s")[0][ids])
    clean = clean / rms(clean)
    if len(ids) != 300 or len(np.unique(ids)) != 300:
        raise ValueError("Invalid held source set")
    rows = {}
    for scene in b.VIEWS[1:]:
        x = np.load(src / (scene+".npy"), mmap_mode="r", allow_pickle=False)
        if x.shape != (300, 2 if side == "wisig" else 4, b.N[side]):
            raise ValueError("Invalid held source geometry")
        log = {k: [] for k in ARMS}
        for i in range(0, 300, 24):
            y = b.tensor(x[i:i+24, 0])
            label = decide(reader, exact(clean[i:i+24]), side)
            signals, choices = outputs(y, bases, fields)
            for k, wave in signals.items():
                v, kind = config(k)
                teacher = signals["PDP0" if kind is None else "LCD0"]
                edit = (wave-teacher).abs().square().mean(1).sqrt()/rms(teacher).flatten()
                pick, fallback = choices[:, v].unbind(1)
                pred = decide(reader, exact(wave), side)
                log[k].append(torch.stack((pred == label, pick == choices[:, 0, 0],
                                           fallback == choices[:, 0, 1], pick != fallback, edit), 1).cpu())
        rows[scene] = {}
        for k, parts in log.items():
            a = torch.cat(parts)
            if not a.isfinite().all():
                raise FloatingPointError("Invalid source diagnostic")
            rows[scene][k] = dict(n=len(a), agree=int(a[:, 0].sum()), action_match=int(a[:, 1].sum()),
                     fallback_match=int(a[:, 2].sum()), active=int(a[:, 3].sum()),
                     relative_rms_pct=float(a[:, 4].mean()*100))
        print("HELD", side, scene, flush=True)
    b.save(ROOT / side / "held.json", rows)


@torch.no_grad()
def predict(side):
    bases, fields = restore(side)
    ref, exact, _ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    held(side, bases, fields, ref, exact)
    guard.end_reader(ref)
    batch = 32 if side == "lora" else 256
    start = time.monotonic()
    data = {k: {} for k in ARMS}
    actions = {}
    for name, view, x, ids in b.observed(side, panel=True):
        records = {k: [] for k in ARMS}
        counts = []
        for i in range(0, len(x), batch):
            y = b.tensor(x[i:i+batch])
            raw = decide(ref, exact(y), side)
            waves, choice = outputs(y, bases, fields)
            counts.append(choice.cpu())
            for k, z in waves.items():
                pred = decide(ref, exact(z), side)
                change = (z-y).abs().square().mean(1).sqrt()/rms(y).flatten()
                records[k].append(torch.stack((raw, pred, change), 1).cpu())
        selected = torch.cat(counts)
        tag = name + "__" + view
        actions[tag] = [[int((row[:, 0] == selected[:, 0, 0]).sum()),
                         int((row[:, 1] == selected[:, 0, 1]).sum()),
                         int((row[:, 0] != row[:, 1]).sum()), len(row)] for row in selected.unbind(1)]
        for k in ARMS:
            data[k][tag] = np.asarray(torch.cat(records[k]).tolist(), dtype=np.float32)
            if view == "clean":
                data[k][name+"__ids"] = ids
        print("PREDICT", side, name, view, len(x), round(time.monotonic()-start, 2), flush=True)
    guard.end_reader(ref)
    b.save(ROOT / side / "actions.json", actions)
    for k, records in data.items():
        dest = ROOT / side / k
        with (dest / "predictions.npz").open("xb") as f:
            np.savez_compressed(f, **records)
        b.save(dest / "complete.json", dict(side=side, arm=k, views=list(b.VIEWS),
               modes=["raw", "restored"], truth_read=False, panel=PANEL,
               shared_prediction_seconds=time.monotonic()-start))
        print("PREDICTIONS_FROZEN", side, k, flush=True)


if __name__ == "__main__":
    policy()
    side = sys.argv[1]
    if side not in b.SIDES:
        raise ValueError("Invalid domain")
    if side == "wisig":
        import rx_run
        rx_run.bind()
    fit(side)
    torch.cuda.empty_cache()
    predict(side)
    subprocess.run([sys.executable, "-Bu", "score_pdv_distill.py", side],
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True)
