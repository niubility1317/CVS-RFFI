"""Source-only extraction, shared feature distillation and standalone frozen inference."""
import sys
import time
import copy
import numpy as np
import torch
from torch.nn import functional as F

import bindings as b
import branch_impact as fusion
import candidate_benefit as candidate
import direct_paired_run as bank
import lcd6_shared as m
import pdv_distill_run as previous
from fit import load, export, policy
from frozen_guide_run import FrozenStudy
from fingerprint_preserve import margin
from lcf_prune_run import benchmark, stats
from lcd6_shared import ARMS, CONFIG, Shared, rms
from noise_reentry import detail_input, UNITS
from panel import PANEL
from predict import decide

CACHE = b.RUNS / "20261221-phase1-lcd6-shared-front-wisig-lora-m12-r01"
RUN = "20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02"
ROOT = b.RUNS / RUN
FIXED_ROOT = b.RUNS / "20261221-phase1-lcd6-fixed-tc1-wisig-lora-m4-r01"
SEED = 2026122166
EPOCHS = 4
STEPS = 2400
MATRICES = ("wave", "feature", "identity")
NAMES = ("total", "terms", "anchor", "changes", "prior", "all_edits",
         "hidden", "chart", "identity", "gradient")


def origin(side):
    if side not in b.SIDES:
        raise ValueError(side)
    return previous.ROOT / side / "LCD6"


def teacher(side):
    folder = origin(side)
    frozen = b.read(folder / "frozen.json")
    previous.validate_meta("LCD6", side, frozen)
    if (frozen["parameters"] != 22015160 or frozen["seed"] != previous.SEED
            or frozen["field_seed"] != previous.old.SEED or frozen["field"] != "half"):
        raise ValueError("Wrong LCD6 origin")
    return load(folder / "final.pt", m.Original("LCD6", b.N[side])).eval().requires_grad_(False)


def signature(side, key):
    family, tc, edits = CONFIG[key]
    return dict(side=side, key=key, parent=str(origin(side)/"final.pt"), seed=SEED,
                family=family, retain_tc=tc, retain_edits=edits, steps=STEPS,
                target_reads=0, U_label_reads=0, f_updated=False)


def validate(side, key, meta):
    if key not in CONFIG or any(meta.get(k) != v for k,v in signature(side, key).items()):
        raise ValueError("Wrong side, parent, readout or incomplete fit")


def select_packets(q, shard):
    ids = q["ids"].reshape(150, 18, -1)
    scene = ids[:, :, 3]
    if (not torch.equal(ids[:, :, 0], ids[:, :1, 0].expand(-1, 18))
            or ids[:, 0, 0].unique().numel() != 150):
        raise ValueError("Wrong source packet order")
    rows = torch.arange(150)
    selected = []
    for j,count in enumerate((2,2,4,2,2,6)):
        valid = scene == j
        if not torch.all(valid.sum(1) == count):
            raise ValueError("Wrong physical view layout")
        positions = valid.nonzero()[:, 1].reshape(150, count)
        selected.append(18*rows + positions[rows, (rows+shard) % count])
    ix = torch.stack(selected, 1).flatten()
    y = q["raw"][0][0][:, ix]
    x = q["x"]
    return torch.cat((y.flatten(0,1), x)), x, ids[:,0,0]


@torch.no_grad()
def extract(lib, y):
    # These are the actual LCD6 candidate waveforms, not outputs from a fitted proxy.
    tc = lib.unit.spectral.base
    a, terms, w, logits, state = tc.prior.represent(y, details=True)
    cached = m.Prepared(tc.prior.coef, (a, terms, w, logits, state))
    _, endpoint, frame, chart = m.surface.chart(cached, y)
    vote = tc.value(chart)
    steps = tc.value.decide(vote)
    z = m.surface.waveform(m.surface.move(frame, steps))
    waves = torch.stack((y, a, endpoint, z), 1)
    hidden = []
    def observe(module, args, out):
        hidden.append(m.summary(out))
    taps = [x.fuse for x in lib.unit.spectral.edits] + [x.combine for x in lib.unit.edits]
    hooks = [layer.register_forward_hook(observe) for layer in taps]
    try:
        options = torch.stack([z] + [net(waves, steps)[0] for net in lib.unit.spectral.edits], 1)
        raw = torch.stack([net(y, z)[0]-z for net in lib.unit.edits], 1)
    finally:
        for hook in hooks:
            hook.remove()
    if len(hidden) != 12:
        raise ValueError("Missing hidden features")
    ctx, local = candidate.describe(options, waves, steps, (vote[-1]>=0).float().mean(0), chart)
    band = torch.stack([fusion.choose(options, h.choice(ctx, local))-z
                        for h in (lib.unit.rank, *lib.others)], 1).mean(1)
    features, delta = fusion.describe(y, z, raw)
    weights = []
    for i, head in enumerate(lib.unit.heads):
        values = head(features)
        weights.extend(head.allocate("LSA"+str(4*i+j), *values) for j in (1,3))
    time_edit = fusion.combine(z, delta, torch.stack(weights).mean(0))-z
    alpha = fusion.orientation(y, z)[0]
    fused = z + (1.-alpha)*band + alpha*time_edit
    return dict(y=y, a=a, terms=terms, weights=w, logits=logits, state=state,
                z=z, changes=torch.stack((band,time_edit),1), fused=fused, chart=chart,
                edits=torch.cat((options[:,1:]-z[:,None],raw),1), hidden=torch.stack(hidden,2))


def ratio(change, desired, scale, floor):
    e = (change-desired).abs().square().mean(-1)
    ref = desired.abs().square().mean(-1)
    d = scale.flatten().view(len(e), *([1]*(e.ndim-1)))
    return (e / (ref+(floor*d).square())).mean()


def correction(sensor, y, z, fused):
    _, d = sensor(detail_input(y, z, fused, True))
    return fused + rms(fused)*d.mean(0)/UNITS


def protection(reader, transform, side, clean, before, after):
    def read(wave):
        return b.forward(reader, transform(wave), side)[0]
    with torch.no_grad():
        confidence, label = read(clean).softmax(1).max(1)
        start = margin(read(before), label)
    end = margin(read(after), label)
    recovery = F.softplus(-end)-F.softplus(-start)
    injury = F.relu(start.clamp(0., 2.)-end-.015)*(start>0)
    return (confidence*(recovery+.9*injury)).mean()


def objective(net, tc, sensor, family, data, x, ref, transform, side):
    y, a, terms = data["y"], data["a"], data["terms"]
    logit, state = data["logits"], data["state"]
    h = net.encode(y, a, terms[:,0], logit, state)
    if tc is None:
        # Deployed editor consumes the original, frozen TC1. Its source output is cached.
        t, z = terms, data["z"]
    else:
        t = net.complete(h, a, terms[:,0], logit)
        z = m.anchor(tc.value, tc.prior.coef, y, a, t, data["weights"], logit, state)
    changes, latent = net.edit(h, y, a, z)
    alpha = fusion.orientation(y, z.detach())[0]
    fused = z + (1.-alpha)*changes[:,0] + alpha*changes[:,1]
    scale = rms(a)
    lt = ratio(t[:,1:], terms[:,1:], scale, .05)
    lz = ratio(z-a, data["z"]-a, scale, .025)
    lc = ratio(changes, data["changes"], scale, .006)
    lp = ratio(fused-a, data["fused"]-a, scale, .025)
    le = lh = lf = lid = lt.new_zeros(())
    if family != "wave":
        edits, features, chart = net.supervision(h, latent, z)
        le = ratio(edits, data["edits"], scale, .01)
        lh = F.smooth_l1_loss(features, data["hidden"])
        lf = F.smooth_l1_loss(chart, data["chart"])
    if family == "identity":
        with torch.no_grad():
            target = correction(sensor, y, data["z"], data["fused"])
        current = correction(sensor, y, z, fused)
        lid = protection(ref, transform, side, x, target, current)
    loss = .35*lt + .5*lz + .45*lc + lp + .20*le + .30*lh + .10*lf + .12*lid
    return loss, torch.stack((loss, lt, lz, lc, lp, le, lh, lf, lid)).detach()


def update(net, opt, *args):
    opt.zero_grad(set_to_none=True)
    loss, log = objective(net, *args)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    if not log.isfinite().all():
        raise FloatingPointError("Invalid loss")
    opt.step()
    return torch.cat((log, norm.view(1)))


def context(teacher_net):
    nre = teacher_net.base.parent.library.base
    return nre.base, nre.base.unit.spectral.base, nre.head[1]


def smoke(side, original, y, x, *, fixed=False):
    lib, tc, sensor = context(original)
    ref, exact, transform = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    row = extract(lib, y)
    with torch.no_grad():
        z, prior = lib(y)
        torch.testing.assert_close(row["z"], z)
        torch.testing.assert_close(row["fused"], prior[:,-1])
        torch.testing.assert_close(m.retain(tc.prior,y)[1], row["terms"][:,0])
    probe = Shared().cuda()
    log = update(probe, torch.optim.AdamW(probe.parameters(), lr=.0001), None if fixed else tc, sensor,
                 "identity", row, x, ref, transform, side)
    if log[-1]<=0 or any(t.grad is not None for t in original.parameters()):
        raise ValueError("Unfrozen teacher or missing student gradient")
    with torch.no_grad():
        for k in (m.FIXED if fixed else ("SFX2", "SFX3", "SFX4")):
            # Construct compact deployments before any target prediction.
            compact = m.build(k, b.N[side], original, probe)
            if fixed:
                core = compact.base.parent.library.base.base
                torch.testing.assert_close(core(y)[0], row["z"])
            a = compact(y)
            torch.testing.assert_close(a[:1], compact(y[:1]), rtol=.001, atol=.001)
            decide(ref, exact(a), side)
            del compact
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS", side, log.tolist(), flush=True)


def prepare(side):
    start = time.monotonic()
    original = teacher(side).cuda()
    lib, _, _ = context(original)
    assigned = bank.ids_for(side)
    used = []
    for j in range(8):
        block = bank.schedule(True, 0, j)[0]
        q = bank.cache(side, j, assigned[j])[block]
        y, x, ids = select_packets(q, j)
        used.append(ids)
        if j == 0:
            smoke(side, original, y[:8].cuda(), x[torch.arange(8)//6].cuda())
        pieces = []
        for t in y.split(32 if side=="lora" else 128):
            part = extract(lib, t.cuda())
            pieces.append({k:v.cpu() for k,v in part.items()})
        data = {k:torch.cat([row[k] for row in pieces]) for k in pieces[0]}
        if any(len(v)!=1950 or not v.isfinite().all() for v in data.values()):
            raise ValueError("Bad same-side teacher tensors")
        file = ROOT / side / f"source{j}.pt"
        with file.open("xb") as f:
            torch.save(dict(side=side, shard=j, parent=str(origin(side)), ids=ids,
                            clean=x.contiguous().clone(), data=data), f)
        print("TEACHER", side, j, len(y), file.stat().st_size, round(time.monotonic()-start,2), flush=True)
        del pieces, data, q
    used = torch.cat(used)
    if used.unique().numel()!=1200 or used.min()<b.ROLES[side][0]:
        raise ValueError("Wrong U coverage")
    b.save(ROOT/side/"source.json", dict(side=side, parent=str(origin(side)), packets=1200,
           source_views=15600, noise_pairs=7200, clean=1200, U_label_reads=0, target_reads=0,
           seconds=time.monotonic()-start))


def read_bank(side, j, ids):
    cache = torch.load(str(CACHE/side/f"source{j}.pt"), mmap=True, weights_only=True, map_location="cpu")
    if (cache["side"]!=side or cache["shard"]!=j or cache["parent"]!=str(origin(side))
            or not torch.equal(cache["ids"], torch.as_tensor(ids.tolist(), dtype=torch.long))):
        raise ValueError("Cross-side or incorrect physical source order")
    return cache


def reuse(side, *, fixed=False):
    # r01 completed source extraction before its Torch 2.1 mmap call failed.
    # Reuse the immutable completed source tensors, not any optimization state.
    info = b.read(CACHE / side / "source.json")
    if (info["side"] != side or info["parent"] != str(origin(side))
            or info["packets"] != 1200 or info["source_views"] != 15600
            or info["target_reads"] or info["U_label_reads"]):
        raise ValueError("Wrong source bank for recovery")
    selected = bank.pieces(bank.ids_for(side)[0])[0]
    q = read_bank(side, 0, selected)
    smoke(side, teacher(side).cuda(), q["data"]["y"][:8].cuda(),
          q["clean"][torch.arange(8)//6].cuda(), fixed=fixed)
    b.save((FIXED_ROOT if fixed else ROOT)/side/"source.json", dict(info, reused_from=str(CACHE/side)))
    print("SOURCE_REUSE", side, flush=True)


def batches(gen):
    slots = torch.randperm(900, generator=gen).view(75,12)
    control = torch.randperm(150, generator=gen).view(75,2)
    for s,c in zip(slots, control, strict=True):
        yield torch.cat((s, s+900, c+1800)), torch.cat((s//6, s//6, c))


def fit(side, family, *, fixed=False):
    if family not in MATRICES or (fixed and family=="wave"):
        raise ValueError(family)
    start = time.monotonic()
    original = teacher(side)
    _, tc, sensor = context(original)
    tc = None if fixed else tc.cuda()
    sensor = sensor.cuda()
    ref, transform, guard = None, None, None
    if family == "identity":
        ref, _, transform = b.get_reader(side)
        guard = FrozenStudy("FG04")
        guard.begin_reader(ref)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    net = Shared().cuda()
    if fixed:
        net.terms.requires_grad_(False)
    if family == "wave":
        for head in (net.features, net.individual, net.chart):
            head.requires_grad_(False)
    optim = torch.optim.AdamW([t for t in net.parameters() if t.requires_grad],
                              lr=.0005, weight_decay=.001, fused=True)
    clock = torch.optim.lr_scheduler.CosineAnnealingLR(optim, STEPS, eta_min=.000015)
    ids = bank.ids_for(side)
    steps, history = 0, []
    for epoch in range(EPOCHS):
        total = torch.zeros(len(NAMES), device="cuda")
        for j in torch.randperm(8, generator=gen).tolist():
            index = bank.schedule(True, 0, j)[0]
            cache = read_bank(side, j, bank.pieces(ids[j])[index])
            for ix, packets in batches(gen):
                batch = {k:v.index_select(0, ix).cuda() for k,v in cache["data"].items()
                         if family!="wave" or k not in ("chart", "edits", "hidden")}
                x = cache["clean"].index_select(0, packets).cuda() if guard else None
                values = update(net, optim, tc, sensor, family, batch, x, ref, transform, side)
                clock.step()
                total += values
                steps += 1
                if steps in (1,10) or steps%300==0:
                    print("FIT", side, family, steps, values.tolist(), round(time.monotonic()-start,2), flush=True)
            del cache
        history.append((total/600).tolist())
    if steps!=STEPS or any(v.grad is not None for v in original.parameters()):
        raise ValueError("Invalid training trajectory")
    if guard:
        guard.end_reader(ref)
    elapsed = time.monotonic()-start
    trainable = sum(t.numel() for t in net.parameters() if t.requires_grad)
    original.cpu()
    net.eval().requires_grad_(False).cpu()
    for key in (m.FIXED if fixed else ARMS):
        if CONFIG[key][0]!=family:
            continue
        dest = (FIXED_ROOT if fixed else ROOT)/side/key
        dest.mkdir()
        student = m.build(key,b.N[side],original,net)
        export(dest/"final.pt", student)
        b.save(dest/"frozen.json", dict(**signature(side,key), **stats(student),
               file_bytes=(dest/"final.pt").stat().st_size, trainable=trainable,
               history=history, names=NAMES, fit_seconds=elapsed,
               peak_MiB=torch.cuda.max_memory_allocated()//2**20))
        print("FROZEN", side, key, flush=True)
        del student


@torch.no_grad()
def held(side, teacher_net, student, ref, exact):
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Held source U layout differs")
    x = b.tensor(b.roles(side, "U_s")[0][ids])
    x = x/rms(x)
    results = {}
    for scene in b.VIEWS[1:]:
        y = np.load(b.source_parent(side)/"R0"/(scene+".npy"), mmap_mode="r", allow_pickle=False)
        values = []
        for j in range(0,300,24):
            target = decide(ref,exact(x[j:j+24]),side)
            t = b.tensor(y[j:j+24,0])
            gt = teacher_net(t)
            pred = student(t)
            a, c = (decide(ref,exact(v),side) for v in (gt,pred))
            ratio_rms = (pred-gt).abs().square().mean(1).sqrt()/rms(gt).flatten()
            values.append(torch.stack((a==target,c==target,a==c,ratio_rms),1).cpu())
        rows = torch.cat(values)
        if len(rows)!=300 or not rows.isfinite().all():
            raise ValueError("Invalid diagnostic waveforms")
        results[scene] = dict(n=300, origin=int(rows[:,0].sum()), current=int(rows[:,1].sum()),
                   matches=int(rows[:,2].sum()), relative_rms_pct=float(rows[:,3].mean()*100))
        print("HELD",side,scene,flush=True)
    return results


@torch.no_grad()
def predict(side,key):
    dest = (FIXED_ROOT if key in m.FIXED else ROOT)/side/key
    validate(side,key,b.read(dest/"frozen.json"))
    student = load(dest/"final.pt", m.build(key,b.N[side])).cuda()
    evaluate(side, key, dest, student)


@torch.no_grad()
def evaluate(side, key, dest, student, parent=None):
    reference = teacher(side)
    fast = copy_shared(reference)
    reference.cuda()
    fast.cuda()
    ref, exact, _ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    view = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"), mmap_mode="r", allow_pickle=False)
    source = b.tensor(view[:36,0])
    models = {"LCD6":reference,"LCD6_shared_directions":fast}
    if parent is not None:
        models["SFX5"] = parent
    models[key] = student
    measured = benchmark(models,source,exact,ref,side)
    del models
    b.save(dest/"cost.json",dict(gpu=torch.cuda.get_device_name(),measurements=measured,
           warmup=4,n=32,peak_MiB=torch.cuda.max_memory_allocated()//2**20))
    b.save(dest/"held.json",held(side, reference, student, ref, exact))
    guard.end_reader(ref)
    del reference, fast
    start = time.monotonic()
    batch = 32 if side=="lora" else 256
    data = {}
    for name,view,x,ids in b.observed(side,panel=True):
        records = []
        for i in range(0,len(x),batch):
            y = b.tensor(x[i:i+batch])
            z = student(y)
            raw, restored = (decide(ref,exact(t),side) for t in (y,z))
            delta = (z-y).abs().square().mean(1).sqrt()/rms(y).flatten()
            records.append(torch.stack((raw,restored,delta),1).cpu())
        data[name+"__"+view] = np.asarray(torch.cat(records).tolist(),dtype=np.float32)
        if view=="clean":
            data[name+"__ids"] = ids
        print("PREDICT",side,key,name,view,len(x),round(time.monotonic()-start,2),flush=True)
    guard.end_reader(ref)
    with (dest/"predictions.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    b.save(dest/"complete.json",dict(side=side,arm=key,views=list(b.VIEWS),modes=["raw","restored"],
           panel=PANEL,truth_read=False,seconds=time.monotonic()-start))
    print("PREDICTIONS_FROZEN",side,key,flush=True)


def copy_shared(teacher_net):
    result = copy.deepcopy(teacher_net)
    result.base.parent.library = m.SharedDirections(result.base.parent.library)
    return result.eval().requires_grad_(False)


if __name__=="__main__":
    policy()
    stage,side,*args = sys.argv[1:]
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    if side=="wisig":
        import rx_run
        rx_run.bind()
    {"prepare":reuse,"fit":fit,"predict":predict}[stage](side,*args)
