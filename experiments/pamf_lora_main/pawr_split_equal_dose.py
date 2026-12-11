"""Frozen-source controlled test of both local correction directions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pawr_split_shortlist as short
from . import pawr_local_equal_dose as eq


audit, dual, prior, previous = short.audit, short.dual, short.prior, short.previous
compact, study, op = short.compact, short.study, short.op
SCENES, PANELS = short.SCENES, short.PANELS
PARENT = "20261211-phase1-pawr-relative-shortlist-lora-wisig-s2026121381-r01"
NATIVE_NAMES = ("native", "fixed_pawr", "parent")
NAMES = (*NATIVE_NAMES, *(f"{g}_{a}" for g in eq.GEOMETRIES for a in eq.ACTIONS))
PANEL_SEED = 2026121393


def prepare(project, side, out):
    root = project/"runs"
    used = (root/previous.old.ORACLE_RUN/side/"fresh",
            *[root/run/side/p for run in (previous.previous, audit.CONTINUATION, audit.FOCUSED,
                                         op.PARENT, short.OP_RUN, PARENT) for p in PANELS])
    study.prepare_panel(project, side, out/"hold0", PANEL_SEED, used)
    study.prepare_panel(project, side, out/"hold1", PANEL_SEED+2, (*used, out/"hold0"))
    print("PAWR_SPLIT_HELD_READY", side, flush=True)


def actual_dose(y, reference, waves, support):
    n = y.shape[-1]
    width = n//support.shape[-1]
    e = (waves-reference[:, None]).unflatten(-1, (-1, width))
    e = e.unflatten(1, (len(eq.GEOMETRIES), len(eq.ACTIONS)))
    y_power = eq.power(y).clamp_min(1e-14)
    realized = (eq.power(e)/y_power[:, None, None, None]).sqrt()
    expected = (eq.power(y.unflatten(-1, (-1, width)))/y_power[:, None]).sqrt()*eq.DOSE
    gap = (realized-expected[:, None, None]*support[:, :, None]).abs()
    if not bool(torch.isfinite(realized).all()) or gap.max() > 1e-6:
        raise ValueError("Signed directions differ in amount or window support")
    total = (eq.power(waves-reference[:, None])/y_power[:, None]).sqrt()
    return total.unflatten(1, (len(eq.GEOMETRIES), len(eq.ACTIONS))).mean(2)


@torch.no_grad()
def predict(project, side, out, panel, batch):
    paths, parent = prior.source_parent(project, side)
    reader = dual.identity.reader(project, side)
    if panel == PANELS[0]:
        study.smoke(paths, parent, reader, side)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    native, amp, dose, cap = compact.teacher(project, side)
    folder, ids, rx, day, _ = study.panel(project, side, out, panel)
    parts = []
    for view in SCENES:
        received = audit.wave_view(folder, side, view, ids, rx, day)
        rows = []
        for i in range(0, len(ids), batch):
            y = dual.io.arr_tensor(received[i:i+batch], "cuda:0")
            e, m = paths(y)
            anchor = study.parent_index(y, e, m, parent)
            ref, waves, support = eq.proposals(y, e, anchor)
            actual = actual_dose(y, ref, waves, support)
            inputs = torch.cat((e[:, 0:1] if side == "wisig" else e[:, 1:2], ref[:, None], waves), 1)
            labels = study.classified(reader, inputs, batch, classes).argmax(2)
            fixed = reader(compact.forward(native, amp, dose, cap, y).contiguous()).argmax(1)
            tx = torch.cat((labels[:, :1], fixed[:, None], labels[:, 1:]), 1)
            count = support.sum(-1)
            rows.append(tuple(np.asarray(v.T.tolist(), dtype=d) for v, d in
                              ((tx, np.int16), (count, np.int16), (actual, np.float32), (anchor, np.int8))))
        parts.append(tuple(np.concatenate(v, axis=-1) for v in zip(*rows, strict=True)))
        print("PAWR_EQUAL_DOSE_PREDICTED", side, panel, view, flush=True)
    pred, count, actual, anchor = (np.stack(v) for v in zip(*parts, strict=True))
    dual.bench.save_npz(out/f"{panel}-policy.npz", side=side, panel=panel, ids=ids, rx=rx, day=day,
        views=SCENES, names=NAMES, pred=pred, count=count, actual=actual, anchor=anchor)
    print("PAWR_EQUAL_DOSE_PREDICTIONS_FROZEN", side, panel, flush=True)


def summary(c, count, actual, anchor, rx):
    paired = dual.packet.pair_summary
    base = dict(zip(NATIVE_NAMES, c[:, :3].sum(2).T.tolist(), strict=True))
    rows, contrasts = {}, {}
    full = np.ones_like(c[1:, 0])
    for i, geometry in enumerate(eq.GEOMETRIES):
        head = len(NATIVE_NAMES)+i*len(eq.ACTIONS)
        eligible = count[:, i] > 0
        mask = eligible[1:]
        dose = actual[1:, i][mask]
        row = dict(active=int(mask.sum()), mean_dose=float(dose.mean()) if len(dose) else None,
                   clean_active=int(eligible[0].sum()), actions={})
        for j, k in enumerate(eq.ACTIONS):
            q = c[:, head+j]
            by_base = {k:paired(q[1:], c[1:, j], full, rx) for j, k in enumerate(NATIVE_NAMES)}
            directions = {k:paired(q[1:], c[1:, 2], mask & (anchor[1:] == j), rx)
                          for j, k in enumerate(("dura_reference", "gain_reference"))}
            row["actions"][k] = dict(correct=q.sum(1).tolist(), parent_same_support=paired(q[1:], c[1:, 2], mask, rx),
                                     direction=directions, **by_base)
        rows[geometry] = row
        classes = {k:c[1:, head+j] for j,k in enumerate(eq.ACTIONS)}
        checks = {}
        for k in ("amplitude", "phase"):
            donor = classes[f"donor_{k}"]
            control = classes[f"received_{k}"]
            checks[k] = dict(
                positive_vs_reverse=paired(donor, classes[f"donor_{k}_reverse"], mask, rx),
                donor_vs_same_dose_received=paired(donor, control, mask, rx),
                reversed_donor_vs_reversed_received=paired(
                    classes[f"donor_{k}_reverse"], classes[f"received_{k}_reverse"], mask, rx),
                extra_rescues=int((mask & donor & ~control & ~c[1:, 2]).sum()),
                additional_harms=int((mask & ~donor & control & c[1:, 2]).sum()))
        joined = np.stack(list(classes.values()), 1)
        checks["oracle"] = dict(all_repair=int((mask & joined.any(1) & ~c[1:, 2]).sum()),
            donor_only=int((mask & joined[:, (0,1,4,5)].any(1) & ~joined[:, (2,3,6,7)].any(1) & ~c[1:, 2]).sum()))
        contrasts[geometry] = checks
    return dict(baselines=base, arms=rows, contrasts=contrasts)


def score(project, side, out):
    ready = []
    for panel in PANELS:
        _, ids, rx, day, _ = study.panel(project, side, out, panel)
        d = dual.bench.load_npz(out/f"{panel}-policy.npz")
        p, count, actual, a = (d[k] for k in ("pred", "count", "actual", "anchor"))
        sizes = (7, len(eq.GEOMETRIES), len(ids))
        if (str(d["side"]) != side or str(d["panel"]) != panel or tuple(d["views"]) != SCENES
                or tuple(d["names"]) != NAMES or p.shape != (7, len(NAMES), len(ids))
                or count.shape != sizes or actual.shape != sizes or a.shape != (7, len(ids))
                or not np.isfinite(actual).all() or actual.min() < 0 or actual.max() > eq.DOSE+1e-6
                or count.min() < 0 or count.max() > (8 if side == "wisig" else 64)
                or (np.any((actual == 0) != (count == 0))) or a.min() < 0 or a.max() > 1
                or p.min() < 0 or p.max() >= dual.identity.CLASSES_PER_SIDE[side]
                or any(not np.array_equal(d[k], x) for k, x in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))
                or (ready and np.intersect1d(ready[0][0], ids).size)):
            raise ValueError("All same-dose complete predictions must precede source truth")
        ready.append((ids, rx, p, count, actual, a))
    parts = []
    for ids, rx, p, count, actual, a in ready:
        truth = dual.identity.source_truth(project, side, ids, rx)
        parts.append((p == truth[None, None], count, actual, a, rx))
    views = dict(zip(PANELS, [summary(*r) for r in parts], strict=True))
    all_data = summary(*(np.concatenate(r, axis=-1) for r in zip(*parts, strict=True)))
    dual.bench.write_json(out/"scores.json", dict(side=side, panels=views, combined=all_data))
    print("PAWR_EQUAL_DOSE_TRUTH_LAST", side, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "predict", "score"))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--panel", choices=PANELS)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    out = a.root/a.side
    if a.stage == "prepare":
        prepare(a.project, a.side, out)
    elif a.stage == "score":
        score(a.project, a.side, out)
    elif a.panel:
        predict(a.project, a.side, out, a.panel, a.batch)
    else:
        p.error("predict requires a panel")


if __name__ == "__main__":
    main()
