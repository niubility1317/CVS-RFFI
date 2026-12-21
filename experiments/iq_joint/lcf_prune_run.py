"""LCF1 compression: source fit and blind inference in separate processes."""
import copy
import sys
import time
import numpy as np
import torch
from torch import nn

import bindings as b
import local_fusion_run as old
from fit import export, load, policy
from frozen_guide_run import FrozenStudy
from lcf_prune import ARMS, Original, Recovery, loss, rms
from panel import PANEL
from predict import decide
from risk_field import FoldLinear

RUN = "20261221-phase1-lcf1-pruning-wisig-lora-m8-r01"
ROOT = b.RUNS / RUN
SEED = 2026124201
STEPS = 600


def check_source(meta, expected):
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("LCF1 parent side, source contract or training metadata mismatch")
    if (meta["steps"], meta["rule"], meta["origin"], meta["seed"], meta["U_label_reads"],
            meta["target_reads"], meta["f_updated"]) != (2400, "local", "LCF0", SEED, 0, 0, False):
        raise ValueError("Unexpected R149 readout or provenance")


def parent(side):
    folder = b.RUNS / old.RUN / side / "LCF1"
    check_source(b.read(folder / "frozen.json"), old.metadata(side, "LCF1"))
    return load(folder / "final.pt", Original("LCF1", b.N[side])).eval().requires_grad_(False)


def stats(net):
    return dict(parameters=sum(p.numel() for p in net.parameters()),
                state_bytes=sum(v.numel() * v.element_size() for v in net.state_dict().values()))


@torch.no_grad()
def cost(net, y):
    # Module MACs only. FFTs, projection, elementwise ops, autograd and functional kernels excluded.
    counts = []
    def add(m, args, out):
        if isinstance(m, FoldLinear):
            width = m.weight.size(1)
        elif isinstance(m, nn.Linear):
            width = m.in_features
        else:
            width = m.weight[0].numel()
        counts.append(out.numel() * width)
    modules = (nn.Linear, nn.Conv1d, nn.Conv2d, FoldLinear)
    hooks = [m.register_forward_hook(add) for m in net.modules() if isinstance(m, modules)]
    try:
        net(y)
    finally:
        for h in hooks:
            h.remove()
    return sum(counts)


@torch.no_grad()
def benchmark(models, source, exact, ref, side):
    runs = {k: [] for k in models}
    macs = {k: cost(m, source[:1]) for k, m in models.items()}
    for i in range(36):
        y = source[i:i+1]
        names = list(models)
        for key in names[i % len(names):] + names[:i % len(names)]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            z = models[key](y)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            decide(ref, exact(z), side)
            torch.cuda.synchronize()
            if i >= 4:
                runs[key].append([(mid-start)*1000, (time.perf_counter()-start)*1000])
    report = {}
    for key, rows in runs.items():
        q = np.percentile(rows, [50, 95], axis=0)
        report[key] = dict(**stats(models[key]), module_MACs=macs[key], n=len(rows),
                           g_ms=q[:, 0].tolist(), gf_ms=q[:, 1].tolist())
    return report


def optimizer(field):
    opt = torch.optim.AdamW(field.parameters(), lr=5.e-5, weight_decay=.001)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=5.e-6)


def update(net, opt, data, ref, transform, side, protect):
    y, anchor, target, x = data
    opt.zero_grad(set_to_none=True)
    error = loss(net.field(y, anchor), target, anchor, x, side, ref, transform, protect)
    error.backward()
    norm = nn.utils.clip_grad_norm_(net.field.parameters(), 1., error_if_nonfinite=True)
    if not error.isfinite() or not norm.isfinite():
        raise FloatingPointError("Non-finite field update")
    opt.step()
    return torch.stack((error.detach(), norm))


@torch.no_grad()
def batch(bank, slots, single, slim, teacher):
    y, a, _, _, x = old.items(bank, 0, slots, single)
    anchor = torch.cat([slim.anchor(t) for t in y.split(32)])
    return y, anchor, teacher.field(y, a), x


def train(side):
    torch.manual_seed(SEED)
    start = time.monotonic()
    folder = ROOT / side
    original = parent(side)
    light = Recovery(ARMS[0], b.N[side], original).eval().requires_grad_(False)
    slim = Recovery(ARMS[1], b.N[side], original).eval().requires_grad_(False)
    models = {k: net.eval().cuda() for k, net in zip(ARMS, (light, slim, copy.deepcopy(slim),
                                                            copy.deepcopy(slim)), strict=True)}
    original.cuda()
    ref, exact, transform = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    ids = old.ids_for(side)
    gen = torch.Generator().manual_seed(SEED)
    shard_order = torch.randperm(8, generator=gen).tolist()
    history = {k: [] for k in ARMS}
    steps = 0
    seen = []
    for j in shard_order:
        block = old.schedule(True, 0, j)[0]
        bank = old.cache(side, j, ids[j])[block]
        seen.append(bank["ids"])
        for slots, single in old.batches(gen):
            data = batch(bank, slots, single, slim, light)
            if not steps:
                source = data[0].clone()
                with torch.no_grad():
                    sample = source[:12]
                    a = original(sample)
                    z = light(sample)
                    torch.testing.assert_close(a, z, atol=1.e-6, rtol=1.e-5)
                    for net in (light, slim):
                        torch.testing.assert_close(net(sample[:1]), net(sample)[:1], atol=.001, rtol=.001)
                    if not torch.equal(decide(ref, exact(a), side), decide(ref, exact(z), side)):
                        raise ValueError("LCF1 control decision differs")
                probe = copy.deepcopy(slim).requires_grad_(False)
                probe.field.requires_grad_(True)
                d = update(probe, optimizer(probe.field)[0], data, ref, transform, side, True)
                if d[1] <= 0 or any(p.grad is not None for p in probe.base.parameters()):
                    raise ValueError("Invalid source-only gradient path")
                del probe
                guard.end_reader(ref)
                print("REAL_CHECKPOINT_NO_QUERY_PASS", side, "max_abs", (a-z).abs().max().item(), flush=True)
                opts = {}
                for k in ARMS[2:]:
                    opts[k] = optimizer(models[k].field.requires_grad_(True))
            for k in ARMS[2:]:
                opt, schedule = opts[k]
                record = update(models[k], opt, data, ref, transform, side, k == ARMS[3])
                schedule.step()
                history[k].append(record)
            steps += 1
            if steps in (1, 10) or steps % 75 == 0:
                print("FIT", side, steps, record.tolist(), round(time.monotonic()-start, 2), flush=True)
    records = torch.cat(seen)
    counts = torch.bincount(records[:, 3]).tolist()
    if steps != STEPS or records[:, 0].unique().numel() != 1200 or counts != [2400,2400,4800,2400,2400,7200]:
        raise ValueError("Incorrect source packet, scene or step coverage")
    guard.end_reader(ref)
    elapsed = time.monotonic() - start
    for k, net in models.items():
        dest = folder / k
        dest.mkdir()
        net.requires_grad_(False).eval()
        export(dest / "final.pt", net)
        hist = torch.stack(history[k]).view(8, 75, 2).mean(1).tolist() if history[k] else []
        b.save(dest / "frozen.json", dict(side=side, arm=k, parent=old.RUN, seed=SEED,
               steps=len(history[k]), source_U=1200 if hist else 0, noise_pairs=21600 if hist else 0,
               scenes=[2*t for t in counts] if hist else [], clean=1200 if hist else 0,
               U_label_reads=0, target_reads=0, f_updated=False, loss_grad_by_shard=hist,
               **stats(net), file_bytes=(dest / "final.pt").stat().st_size))
        print("FROZEN", side, k, flush=True)
    measurements = benchmark({"LCF1": original, **models}, source, exact, ref, side)
    guard.end_reader(ref)
    b.save(folder / "cost.json", dict(gpu=torch.cuda.get_device_name(), shared_fit_seconds=elapsed,
           peak_MiB=torch.cuda.max_memory_allocated() // 2**20, warmup=4, quantiles=[50,95],
           measurements=measurements))


def validate_freeze(side, key, meta):
    expected = (side, key, old.RUN, SEED, STEPS if key in ARMS[2:] else 0, 0, 0, False)
    fields = ("side", "arm", "parent", "seed", "steps", "U_label_reads", "target_reads", "f_updated")
    if key not in ARMS or tuple(meta.get(k) for k in fields) != expected:
        raise ValueError("Wrong side or incomplete source-only freeze")


@torch.no_grad()
def predict(side):
    folder = ROOT / side
    nets = {}
    for k in ARMS:
        dest = folder / k
        validate_freeze(side, k, b.read(dest / "frozen.json"))
        net = load(dest / "final.pt", Recovery(k, b.N[side]))
        nets[k] = net.eval().requires_grad_(False).cuda()
    base = nets[ARMS[1]].base.state_dict()
    for k in ARMS[2:]:
        other = nets[k].base.state_dict()
        if other.keys() != base.keys() or any(not torch.equal(v, other[n]) for n, v in base.items()):
            raise ValueError("Pruned anchors differ")
    ref, exact, _ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    start = time.monotonic()
    result = {k: {} for k in ARMS}
    batch_size = 32 if side == "lora" else 256
    for name, view, x, ids in b.observed(side, panel=True):
        records = {k: [] for k in ARMS}
        for i in range(0, len(x), batch_size):
            y = b.tensor(x[i:i+batch_size])
            raw = decide(ref, exact(y), side)
            anchor = nets[ARMS[1]].anchor(y)
            for k, net in nets.items():
                z = net(y) if k == ARMS[0] else net.field(y, anchor)
                change = rms(z-y).flatten() / rms(y).flatten()
                pred = decide(ref, exact(z), side)
                records[k].append(torch.stack((raw, pred, change), 1).cpu())
        for k in ARMS:
            result[k][name+"__"+view] = np.asarray(torch.cat(records[k]).tolist(), dtype=np.float32)
            if view == "clean":
                result[k][name+"__ids"] = ids
        print("PREDICT", side, name, view, len(x), round(time.monotonic()-start, 2), flush=True)
    guard.end_reader(ref)
    for k, data in result.items():
        dest = folder / k
        with (dest / "predictions.npz").open("xb") as f:
            np.savez_compressed(f, **data)
        b.save(dest / "complete.json", dict(side=side, arm=k, views=list(b.VIEWS),
               modes=["raw", "restored"], truth_read=False, panel=PANEL,
               shared_prediction_seconds=time.monotonic()-start))
        print("PREDICTIONS_FROZEN", side, k, flush=True)


if __name__ == "__main__":
    policy()
    action, side = sys.argv[1:]
    if side not in b.SIDES:
        raise ValueError(side)
    if side == "wisig":
        import rx_run
        rx_run.bind()
    {"train": train, "predict": predict}[action](side)
