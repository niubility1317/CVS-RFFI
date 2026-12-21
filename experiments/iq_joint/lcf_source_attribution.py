"""Source-only factorial attribution of frozen LCF1 compression, no target reads or updates."""
import sys
from pathlib import Path
import numpy as np
import torch
import bindings as b
from fit import load, policy
from frozen_guide_run import FrozenStudy
from lcf_prune import ARMS, Recovery, rms
from lcf_prune_run import ROOT, validate_freeze
from predict import decide

DEST = b.RUNS / "20261221-phase1-lcf1-source-ablation-wisig-lora-m2-r01"
PAIRS = (("P-full", "P-half"), ("S-full", "S-half"), ("N-full", "N-half"),
         ("P-full", "S-full"), ("S-full", "N-full"), ("P-half", "S-half"),
         ("S-half", "N-half"), ("P-full", "N-half"), ("N-half", "LCP2"),
         ("LCP2", "LCP3"), ("P-full", "LCP3"))


def load_models(side):
    models = {}
    for key in ARMS:
        folder = ROOT / side / key
        validate_freeze(side, key, b.read(folder / "frozen.json"))
        models[key] = load(folder / "final.pt", Recovery(key, b.N[side])).eval().requires_grad_(False).cuda()
    return models


def held(side):
    clean, _, labels = b.roles(side, "U_s")
    ids = b.held_ids(side)
    if labels is not None or len(ids) != 300 or len(np.unique(ids)) != 300:
        raise ValueError("Unexpected source cohort or identity labels")
    x = b.tensor(clean[ids])
    return x / rms(x)


def observations(side, scene, clean):
    if side not in b.SIDES or scene not in b.VIEWS:
        raise ValueError("Invalid source condition")
    if scene == "clean":
        return clean
    a = np.load(b.source_parent(side) / "R0" / (scene + ".npy"), mmap_mode="r", allow_pickle=False)
    if a.shape != (300, 2 if side == "wisig" else 4, b.N[side]) or a.dtype != np.complex64:
        raise ValueError("Invalid held observations")
    return b.tensor(a[:, 0])


@torch.no_grad()
def inspect(nets, y, smoke):
    whole = nets["LCP0"]
    cache = {}
    def capture_n(module, args, result):
        cache["N"] = result[0]

    def capture_s(module, args, result):
        cache["S"] = result

    srk = whole.base.parent
    hooks = [srk.library.register_forward_hook(capture_n), srk.register_forward_hook(capture_s)]
    try:
        cache["P"] = whole.anchor(y)
    finally:
        for hook in hooks:
            hook.remove()
    waves = {name + "-" + width: nets[key].field(y, a)
             for name, a in cache.items() for key, width in (("LCP0", "full"), ("LCP1", "half"))}
    for key in ("LCP2", "LCP3"):
        waves[key] = nets[key].field(y, cache["N"])
    if smoke:
        for key, name in zip(ARMS, ("P-full", "N-half", "LCP2", "LCP3"), strict=True):
            torch.testing.assert_close(waves[name], nets[key](y), atol=1.e-6, rtol=1.e-5)
    return waves


@torch.no_grad()
def study(side):
    if side not in b.SIDES:
        raise ValueError(side)
    if side == "wisig":
        import rx_run
        rx_run.bind()
    folder = DEST / side
    folder.mkdir()
    nets = load_models(side)
    ref, exact, _ = b.get_reader(side)
    check = FrozenStudy("FG04")
    check.begin_reader(ref)
    x = held(side)
    rows = {}
    for scene in b.VIEWS:
        observed = observations(side, scene, x)
        cases = {a+" -> "+z: [] for a, z in PAIRS}
        for i in range(0, len(x), 24):
            sl = slice(i, i+24)
            label = decide(ref, exact(x[sl]), side)
            smoke = scene == "clean" and i == 0
            waves = inspect(nets, observed[sl], smoke)
            pred = {k: decide(ref, exact(w), side) for k, w in waves.items()}
            if smoke:
                print("REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
            for a, z in PAIRS:
                before, after = pred[a] == label, pred[z] == label
                err = (rms(waves[z]-waves[a]) / rms(waves[a])).flatten()
                cases[a+" -> "+z].append(torch.stack([before, after, ~before & after, before & ~after,
                                                       pred[a] != pred[z], err], 1).cpu())
        rows[scene] = {}
        for name, log in cases.items():
            obs = torch.cat(log)
            if len(obs) != 300 or not obs.isfinite().all():
                raise ValueError("Incomplete or non-finite source diagnostic")
            before, after, fix, harm, changed = obs[:, :5].sum(0).int().tolist()
            rows[scene][name] = dict(n=len(obs), before=before, after=after, fix=fix, harm=harm,
                                     changed=changed, mean_relative_rms_pct=float(obs[:, 5].mean()*100))
        print("HELD", side, scene, flush=True)
    check.end_reader(ref)
    b.save(folder / "attribution.json", dict(side=side, rows=rows, source_packets=300,
           U_label_reads=0, target_reads=0, updates=0, reference="same-side clean frozen PAMF"))


if __name__ == "__main__":
    policy()
    study(sys.argv[1])
