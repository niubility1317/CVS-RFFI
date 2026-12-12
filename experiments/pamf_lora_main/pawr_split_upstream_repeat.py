"""Independent WiSig source-U replication of the frozen upstream model, without training."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_split_upstream_consensus as study


q, parent = study.q, study.parent
PARENT = "20261212-phase1-pawr-upstream-consensus-lora-wisig-s2026121893-r01"
SEEDS = (2026121903, 2026121904)
TAG = "PAWR_UPSTREAM_REPEAT"


def frozen(project, threshold, cut):
    src = project / "runs" / PARENT / "wisig" / "upstream-consensus.pt"
    d = torch.load(src, map_location="cpu", weights_only=True)
    if (d["side"]!="wisig" or d["parent"]!=study.PARENT or tuple(d["modes"])!=study.MODES
            or not torch.equal(d["threshold"], threshold) or not torch.equal(d["clean_cut"], cut)):
        raise ValueError("Expected the frozen WiSig 1893 model with its original thresholds")
    models = nn.ModuleDict(dict(dura=parent.ConditionalMeasurement(), gain=parent.ConditionalMeasurement(),
                                gate=study.Consensus()))
    models.load_state_dict(d["state"], strict=True)
    return models.eval().requires_grad_(False).cuda()


@torch.no_grad()
def repeat(project, out):
    start = time.perf_counter()
    side = "wisig"
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    _, _, threshold, cut = parent.route.parent_models(project, side)
    models = frozen(project, threshold, cut)
    y = torch.randn(3, 256, device="cuda", dtype=torch.complex64)
    obs, d, g, _, _ = study.observations(paths, y)
    bd, bg = models.dura(obs, d)[0], models.gain(obs, g)[0]
    est, w = models.gate(obs, bd, bg)
    opposite, rev = models.gate(obs, bg, bd)
    torch.testing.assert_close(est, opposite, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(w, rev[..., (1, 0, 2)], atol=1e-6, rtol=1e-5)
    refs, _, _, _, _, _, _, _, _, _ = study.observe(y, state, models)
    torch.testing.assert_close(refs[:, 1], parent.endpoint.common_reference(y, paths, selector), rtol=3e-5, atol=3e-6)
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    earlier = (parent.marginal.SEED, parent.patch.SEED, parent.axis.SEED, parent.cross.SEED,
               parent.targets.SEED, parent.previous.SEED, parent.SEED, study.previous.SEED, study.SEED)
    outputs, used = [], set()
    for seed in SEEDS:
        excluded = tuple(((450, 450), p) for p in earlier)
        _, _, _, _, _, bank, panels = parent.marginal.source_roles(project, side, seed=seed, extra_exclusions=excluded)
        for rows in panels:
            ids = set(bank["physical_u_rows"][rows].tolist())
            if len(ids)!=450 or not used.isdisjoint(ids):
                raise ValueError("Independent WiSig repeat needs disjoint physical source-U packets")
            used.update(ids)
            outputs.append(study.evaluate(project, side, bank, rows, state, models, reader, 48, threshold, cut))
            print(f"{TAG}_PANEL", len(outputs), len(used), flush=True)
        earlier += (seed,)
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, parent=PARENT, hold=[450]*4, panels=outputs,
        modes=study.MODES, arms=study.ARMS, readouts=study.READOUTS, elapsed_seconds=time.perf_counter()-start,
        noise_paths=("dura", "gain", "adaptive"), noise_keys=("active","cosine","along","orthogonal_power","relative_mse_reduction","rms"),
        primary=("fixed_0.05", "adaptive_half", "refit"), secondary=("fixed_0.05", "adaptive", "matched_output"),
        claim="Fixed 1893 WiSig checkpoint and thresholds, four additional independent source-U groups."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig",))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    out = args.run/args.side
    if (out/"source-u.json").exists():
        raise FileExistsError("Frozen repeat output already exists")
    repeat(args.project, out)
