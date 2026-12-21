"""Source-only B1 attribution of the frozen LCD3 deployment graph, including PDP3."""
import sys
import numpy as np
import torch
from torch import nn
import bindings as b
from fit import policy, load
from pdv_distill_run import ROOT, Recovery, validate_meta
from risk_field import FoldLinear

DEST = b.RUNS / "20261221-phase1-pdv4-lcf1-module-cost-wisig-lora-m2-r01"
STAGES = ("TC1", "spectral_edits", "spectral_rank", "local_edits", "fusion_sensor",
          "direction_risk", "PDV4_policy", "LCF1_field")


def group(name):
    prefix = "base.parent.library.base.base."
    if name.startswith(prefix + "unit.spectral.base."):
        return "TC1"
    if name.startswith(prefix + "unit.spectral.edits."):
        return "spectral_edits"
    if name.startswith((prefix+"unit.rank.", prefix+"others.")):
        return "spectral_rank"
    if name.startswith(prefix+"unit.edits."):
        return "local_edits"
    if name.startswith("base.parent.library.base."):
        return "fusion_sensor"
    if name.startswith("base.parent."):
        return "direction_risk"
    if name.startswith("base."):
        return "PDV4_policy"
    if name.startswith("field."):
        return "LCF1_field"
    raise ValueError(name)


def modules(net, packet):
    counts = {k: dict(params=0, module_mac=0, calls=0) for k in STAGES}
    for name, p in net.named_parameters():
        counts[group(name)]["params"] += p.numel()

    def capture(target):
        def hook(layer, args, result):
            if isinstance(layer, FoldLinear):
                width = layer.weight.size(1)
            elif isinstance(layer, nn.Linear):
                width = layer.in_features
            else:
                width = layer.weight[0].numel()
            target["module_mac"] += result.numel()*width
            target["calls"] += 1
        return hook

    types = (FoldLinear, nn.Linear, nn.Conv1d, nn.Conv2d)
    hooks = [x.register_forward_hook(capture(counts[group(name)]))
             for name, x in net.named_modules() if isinstance(x, types)]
    try:
        result = net(packet)
    finally:
        for h in hooks:
            h.remove()
    return counts, result


@torch.no_grad()
def profile(side):
    if side not in b.SIDES:
        raise ValueError(side)
    if side == "wisig":
        import rx_run
        rx_run.bind()
    dest = DEST / side
    dest.mkdir()
    path = ROOT / side / "LCD3"
    validate_meta("LCD3", side, b.read(path/"frozen.json"))
    net = load(path/"final.pt", Recovery("LCD3", b.N[side])).cuda().eval()
    data = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"), mmap_mode="r", allow_pickle=False)
    if data.shape != (300, 2 if side == "wisig" else 4, b.N[side]) or data.dtype != np.complex64:
        raise ValueError("Wrong held U geometry")
    source = b.tensor(data[:36, 0])
    counts, first = modules(net, source[:1])
    ref = b.read(ROOT/side/"cost.json")["measurements"]["LCD3"]
    if (sum(a["params"] for a in counts.values()) != ref["parameters"] or
            sum(a["module_mac"] for a in counts.values()) != ref["module_MACs"]):
        raise ValueError("Incomplete module accounting")
    print("REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    unit = net.base.parent.library.base.base.unit
    boundaries = ((unit.spectral.edits[0], "pre"), (unit.spectral.edits[-1], "post"),
                  (unit.edits[0], "pre"), (unit.edits[-1], "post"),
                  (net.base.parent.library.base.head[1], "post"),
                  (net.base.parent, "post"), (net.base, "post"))
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)]
    order = []

    def mark(i):
        def hook(*_):
            order.append(i)
            markers[i].record()
        return hook

    hooks = [(obj.register_forward_pre_hook if position == "pre" else obj.register_forward_hook)(mark(j))
             for j, (obj, position) in enumerate(boundaries, 1)]
    samples = []
    try:
        for i in range(len(source)):
            y = source[i:i+1]
            order.clear()
            torch.cuda.synchronize()
            markers[0].record()
            z = net(y)
            markers[-1].record()
            markers[-1].synchronize()
            if order != list(range(1, len(STAGES))):
                raise ValueError("Unexpected execution order")
            if i == 0:
                torch.testing.assert_close(z, first)
            if i >= 4:
                samples.append([a.elapsed_time(c) for a, c in zip(markers[:-1], markers[1:], strict=True)])
    finally:
        for h in hooks:
            h.remove()
    t = np.asarray(samples)
    if not np.isfinite(t).all() or t.shape != (32,8) or t.min() < 0:
        raise ValueError("Invalid source timings")
    for j,k in enumerate(STAGES):
        counts[k].update(mean_ms=float(t[:, j].mean()), p50_ms=float(np.median(t[:, j])),
                         p95_ms=float(np.percentile(t[:, j], 95)),
                         share=float(100*t[:, j].sum()/t.sum()))
    b.save(dest/"profile.json",dict(side=side, checkpoint="LCD3", source="held U", n=len(t),
           gpu=torch.cuda.get_device_name(), stages=counts, target_reads=0, updates=0,
           instrumented_mean_ms=float(t.sum(1).mean())))
    print("PROFILE_COMPLETE", side, len(t), flush=True)


if __name__ == "__main__":
    policy()
    profile(sys.argv[1])
