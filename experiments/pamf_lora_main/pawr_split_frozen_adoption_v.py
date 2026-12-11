"""Verify the fixed 20% protected-waveform policy on disjoint source V."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pawr_split_frozen_adoption as adoption
from . import pawr_split_group_source_v as source_v


fixed, compact, study, prior, dual = adoption.fixed, adoption.compact, adoption.study, adoption.prior, adoption.dual
PANELS, SCENES, audit = source_v.PANELS, source_v.SCENES, source_v.audit
SOURCE_RUNS = {
    "wisig": "20261211-phase1-pawr-frozen-adoption-wisig-s2026121513-r02",
    "lora": "20261211-phase1-pawr-frozen-adoption-lora-wisig-s2026121513-r01",
}
ALREADY_WISIG = "20261211-phase1-pawr-sample-wisig-source-v-s2026121473-r01"
SEED, RATE, RULE = 2026121521, .20, "frozen_merit"
BASE = ("native", "fixed_pawr", "iq_reference")
NAMES = (*BASE, "selected", "received_only", "donor_only")


def prepare(project, side, out):
    seen = ()
    if side == "wisig":
        prior_run = project / "runs" / ALREADY_WISIG / side
        seen = tuple(dual.bench.load_npz(prior_run / panel / "manifest.npz")["ids"] for panel in PANELS)
    source_v.prepare(project, side, out, extra_seen=seen, seed=SEED)


def cutoff(project, side):
    root = project / "runs" / SOURCE_RUNS[side] / side
    state = torch.load(root / "frozen-adoption.pt", weights_only=True, map_location="cpu")
    if (state["side"] != side or state["parent"] != adoption.PARENT or state["dose"] != fixed.DOSE
            or tuple(state["modes"]) != adoption.MODES):
        raise ValueError("Unexpected same-side frozen source-U adoption result")
    limits = state["cuts"][0]
    if limits.shape != (len(adoption.RATES), len(adoption.CONTROLS) + len(adoption.MODES)) or not bool(limits.isfinite().all()):
        raise ValueError("Expected finite, frozen source-U cutoff matrix")
    return float(limits[adoption.RATES.index(RATE), adoption.CONTROLS.index(RULE)])


@torch.no_grad()
def predict(project, side, out, panel_name, batch):
    paths, parent = prior.source_parent(project, side)
    reader = dual.identity.reader(project, side)
    study.smoke(paths, parent, reader, side)
    direction, rank = fixed.robust.frozen_raw(project, side), adoption.load_rank(project, side)
    limit = cutoff(project, side)
    model, amp, dose, cap = compact.teacher(project, side)
    folder, ids, rx, day = source_v.panel(side, out, panel_name)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    parts = []
    for scene in SCENES:
        iq = audit.wave_view(folder, side, scene, ids, rx, day)
        batches = []
        for i in range(0, len(ids), batch):
            y = dual.io.arr_tensor(iq[i:i+batch], "cuda:0")
            end, ref, candidate, actions, support, _, ctrl, choice, anchor = adoption.observe(y, paths, parent, direction, rank, gate_features=False)
            windows = support.sum(1)
            accept = (ctrl[:, adoption.CONTROLS.index(RULE)] > limit) & (windows > 0)
            native = end[:, 0 if side == "wisig" else 1]
            pawr = compact.forward(model, amp, dose, cap, y)
            clean_base = torch.stack((native, pawr, ref), 1)
            revisions = torch.stack((candidate, actions[:, 0], actions[:, 1]), 1)
            applied = torch.where(accept[:, None, None], revisions, ref[:, None])
            logits = study.classified(reader, torch.cat((clean_base, applied), 1), batch, classes).argmax(2)
            batches.append(tuple(np.asarray(t.tolist(), dtype=d) for t, d in
                                 ((logits.T, np.int16), (accept, bool), (windows, np.int16), (choice, np.int8), (anchor, np.int8))))
        parts.append(tuple(np.concatenate(v, axis=-1) for v in zip(*batches, strict=True)))
        print("PAWR_ADOPTION_V_PREDICTED", side, panel_name, scene, flush=True)
    p, use, windows, choice, anchor = (np.stack(v) for v in zip(*parts, strict=True))
    dual.bench.save_npz(out / f"{panel_name}-adoption.npz", side=side, panel=panel_name, source_run=SOURCE_RUNS[side], rule=RULE,
        cutoff=limit, nominal_rate=RATE, dose=fixed.DOSE, names=NAMES, views=SCENES, ids=ids, rx=rx, day=day,
        pred=p, use=use, windows=windows, choice=choice, anchor=anchor)
    print("PAWR_ADOPTION_V_FROZEN", side, panel_name, flush=True)


def summarize(ok, use, windows, choice, anchor, rx):
    base = {name: ok[:, i] for i, name in enumerate(NAMES)}
    a = base["selected"][1:]
    everything = np.ones_like(use[1:])
    paired = {name: dual.packet.pair_summary(a, v[1:], everything, rx) for name, v in base.items() if name != "selected"}
    components = {}
    for i, name in enumerate(("dura_reference", "gain_reference")):
        mask = use[1:] & (anchor[1:] == i)
        components[name] = {key: dual.packet.pair_summary(a, base[key][1:], mask, rx) for key in ("iq_reference", "received_only", "donor_only")} if mask.any() else {}
    clean = {name: [int((base["selected"][0] & ~v[0]).sum()), int((~base["selected"][0] & v[0]).sum())]
             for name, v in base.items() if name != "selected"}
    return dict(correct={name: v.sum(1).tolist() for name, v in base.items()}, edits=use.sum(1).tolist(),
        windows=(windows * use).sum(1).tolist(), choice=np.bincount(choice[1:][use[1:]], minlength=len(fixed.ACTIONS)).tolist(),
        clean=clean, paired=paired, components=components)


def score(project, side, out):
    ready = []
    limit = cutoff(project, side)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    for name in PANELS:
        _, ids, rx, day = source_v.panel(side, out, name)
        d = dual.bench.load_npz(out / f"{name}-adoption.npz")
        p, use, windows, c, a = (d[k] for k in ("pred", "use", "windows", "choice", "anchor"))
        shape = (len(SCENES), len(ids))
        if (str(d["side"]) != side or str(d["panel"]) != name or str(d["source_run"]) != SOURCE_RUNS[side]
                or str(d["rule"]) != RULE or float(d["cutoff"]) != limit or float(d["nominal_rate"]) != RATE or float(d["dose"]) != fixed.DOSE
                or tuple(d["views"]) != SCENES or tuple(d["names"]) != NAMES or p.shape != (shape[0], len(NAMES), shape[1])
                or p.min() < 0 or p.max() >= classes or any(v.shape != shape for v in (use, windows, c, a))
                or np.any(use & (windows <= 0)) or c.min() < 0 or c.max() >= len(fixed.ACTIONS) or a.min() < 0 or a.max() > 1
                or any(not np.array_equal(d[k], v) for k, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))
                or (ready and np.intersect1d(ready[0][0], ids).size)):
            raise ValueError("Require both frozen disjoint source-V panels before attaching true TX")
        ready.append((ids, rx, p, use, windows, c, a))
    observed = []
    summaries = {}
    for name, (ids, rx, p, use, windows, c, a) in zip(PANELS, ready, strict=True):
        truth = dual.identity.source_truth(project, side, ids, rx)
        entry = (p == truth[None, None], use, windows, c, a, rx)
        observed.append(entry)
        summaries[name] = summarize(*entry)
    result = summarize(*(np.concatenate(v, axis=-1) for v in zip(*observed, strict=True)))
    original_pass = all(result["paired"][key]["ci95_pp"][0] > 0 and all(
        row["paired"][key]["net"] > 0 and row["correct"]["selected"][0] >= row["correct"][key][0]
        and sum(row["edits"][1:]) > 0 for row in summaries.values()) for key in BASE[:2])
    complement_pass = all(result["paired"][key]["net"] > 0 for key in NAMES[-2:])
    dual.bench.write_json(out / "scores.json", dict(side=side, rate=RATE, cutoff=limit, parent=SOURCE_RUNS[side], rule=RULE,
                         panels=summaries, total=result, original_pass=original_pass, complement_pass=complement_pass,
                         formal=original_pass and complement_pass))
    print("PAWR_ADOPTION_V_TRUTH_LAST", side, original_pass, complement_pass, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "predict", "score"))
    parser.add_argument("side", choices=("wisig", "lora"))
    parser.add_argument("project", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    out = args.root / args.side
    if args.stage == "prepare":
        prepare(args.project, args.side, out)
    elif args.stage == "score":
        score(args.project, args.side, out)
    elif args.panel:
        predict(args.project, args.side, out, args.panel, args.batch)
    else:
        parser.error("predict requires a panel")
