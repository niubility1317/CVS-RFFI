"""Single-source supervised utility learning and truth-last source-V testing."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import pawr_identity_route_study as prev
from . import pawr_regret as model


dual, compact, branch = prev.dual, prev.compact, prev.base
PARENT = "20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r01"
CORRECTED = "20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r02"
SEED, PANEL_SEED, STEPS = 2026121261, 2026121267, 2000
PANELS = ("panel0", "panel1", "parent_fresh", "fresh")
RATE = (.005, .01, .02, .05, .10)
SCENES = dual.bench.SCENES
ALL_ROWS = ("native", "pawr", *model.NAMES, *model.MODES)


def old_root(project):
    return project/"runs"/PARENT


def source_parent(project, side):
    actual, paths, rankers = prev.load(project, old_root(project)/side/"identity_routing.pt")
    if actual != side:
        raise ValueError("Expected the exact same-source category-preservation checkpoint")
    return paths.eval().requires_grad_(False), rankers[1]


def practical_views(project, side, bank, rows):
    clean = bank["clean"][rows.tolist()]
    groups, ids = bank["source_group_rows"], bank["physical_u_rows"]
    channel = prev.replay
    sim = channel.archive_channel(project/"releases"/channel.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py") if side == "wisig" else None
    yield clean
    # Pass only source-role physical IDs and scenario names into the simulator.
    packets = [np.asarray(x.tolist(), dtype=np.complex64) for x in clean]
    for scenario in SCENES[1:]:
        rendered = []
        for i, packet in zip(rows.tolist(), packets, strict=True):
            session = "source-u-regret-" + str(int(groups[i]))
            if side == "wisig":
                y, _ = channel.replay_wisig(packet, session, "fit", "regret-u-"+str(ids[i]), scenario, sim)
            else:
                y, _ = channel.replay_lora(packet, session, int(i)+20_000_000, scenario)
            rendered.append(np.asarray(y, dtype=np.complex64))
        yield dual.io.arr_tensor(np.stack(rendered), "cpu")


@torch.no_grad()
def smoke(paths, parent, side, reader):
    length = 256 if side == "wisig" else 8192
    y = torch.randn(2, length, dtype=torch.complex64, device="cuda:0")
    p, mid = paths(y)
    c, z, ix, _ = model.proposals(y, p, mid, parent)
    rev, back, flipped, _ = model.proposals(y, p.flip(1), mid.flip(1), parent)
    torch.testing.assert_close(c, rev, rtol=2e-5, atol=3e-6)
    torch.testing.assert_close(z, back, rtol=2e-5, atol=3e-6)
    torch.testing.assert_close(ix, 1-flipped)
    rms = branch.power(y).sqrt()
    for j, cap in ((2,.003),(3,.006)):
        if not bool(((branch.power(c[:,j]-c[:,0]).sqrt()/rms) <= cap+1e-6).all()):
            raise ValueError("Amplitude correction violates its RMS cap")
    if not bool(z.isfinite().all() and reader(c[:, 0]).isfinite().all()):
        raise ValueError("Real-checkpoint smoke produced nonfinite evidence")
    print("PAWR_REGRET_NO_QUERY_PASS", side, flush=True)


@torch.no_grad()
def cache(project, side, paths, parent, reader, bank, rows, batch):
    clean = torch.cat([reader(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)])
    batches = []
    for view, received in enumerate(practical_views(project, side, bank, rows)):
        for i in range(0, len(rows), batch):
            y = received[i:i+batch].cuda()
            endpoints, mid = paths(y)
            c, f, _, _ = model.proposals(y, endpoints, mid, parent)
            logits = torch.stack([reader(c[:,j]) for j in range(c.shape[1])], 1)
            payoff, confidence = model.teacher_payoff(clean[i:i+batch], logits)
            if not all(bool(x.isfinite().all()) for x in (clean, logits, f)):
                raise ValueError("Nonfinite source-only calibration evidence")
            batches.append((f.cpu(), payoff.cpu(), confidence.cpu()))
        print("PAWR_REGRET_CACHE", side, SCENES[view], len(rows), flush=True)
    return tuple(torch.cat(xs) for xs in zip(*batches, strict=True))


def calibrate(score, change, clean_n, offset):
    best, k = score.max(1)
    events = change.gather(1, (k+offset)[:, None]).squeeze(1)
    cutoffs = torch.unique(best[best > 0]).sort(descending=True).values.tolist()
    winner = (0., 0, 2.)
    trial = dict(gained=0, lost=0, coverage=0, clean_edits=0)
    for cut in cutoffs:
        # Include every packet with the same utility or none of them.
        threshold = float(torch.nextafter(best.new_tensor(cut), best.new_tensor(-torch.inf)))
        use = best > threshold
        count = int(use[clean_n:].sum())
        gain = int(((events[clean_n:] == 1) & use[clean_n:]).sum())
        loss = int(((events[clean_n:] == -1) & use[clean_n:]).sum())
        if count > .10 * (len(best)-clean_n) or gain < 2 or bool(((events[:clean_n] == -1) & use[:clean_n]).any()):
            continue
        key = (gain - 1.25*loss, -count, threshold)
        if key > winner:
            winner = key
            trial = dict(gained=gain, lost=loss, coverage=count, clean_edits=int(use[:clean_n].sum()))
    return winner[-1], trial


def models():
    return (model.Utility(1).cuda(), model.Utility(3).cuda())


def fit(project, side, out, batch):
    start = time.perf_counter()
    torch.manual_seed(SEED)
    paths, parent = source_parent(project, side)
    teacher = dual.identity.reader(project, side)
    smoke(paths, parent, side, teacher)
    bank, train, hold = compact.source(project, side)
    if np.intersect1d(train, hold).size or len(train) != 720 or len(hold) != 120:
        raise ValueError("Training requires the declared disjoint 720/120 source-U split")
    f, r, w = cache(project, side, paths, parent, teacher, bank, train, batch)
    cal, payoff, _ = cache(project, side, paths, parent, teacher, bank, hold, batch)
    del teacher, bank
    profile = dict(parameters={}, calibration={}, fit_views=len(f), hold_views=len(cal),
                   different=torch.stack(((r==1).sum(0),(r==-1).sum(0))).tolist(),
                   cache_seconds=time.perf_counter()-start)
    variants = models()
    for key, gate in zip(model.HEADS, variants, strict=True):
        opt = torch.optim.AdamW(gate.parameters(), lr=.00035, weight_decay=.001)
        rng = torch.Generator().manual_seed(SEED)
        for step in range(1, STEPS+1):
            ix = torch.randint(len(f), (64,), generator=rng)
            loss = model.loss(gate, key, f[ix].cuda(), r[ix].cuda(), w[ix].cuda())
            grad = dual.step_update(loss, opt, list(gate.parameters()))
            opt.step()
            if step in (1,500,1000,1500,STEPS):
                print("PAWR_REGRET_FIT", side, key, step, float(loss.detach()), float(grad), flush=True)
        gate.eval().requires_grad_(False)
        profile["parameters"][key] = sum(p.numel() for p in gate.parameters())
    with torch.no_grad():
        both = [model.utilities(variants, x.cuda()) for x in cal.split(batch)]
        merged = tuple(torch.cat(xs).cpu() for xs in zip(*both, strict=True))
    cuts = []
    for key, score, offset in zip(model.MODES, model.actions_from_scores(merged), (0,0,0,1), strict=True):
        threshold, counts = calibrate(score, payoff, len(hold), offset)
        cuts.append(threshold)
        profile["calibration"][key] = dict(cutoff=threshold, **counts)
    compact.save(out/"policy.pt", dict(side=side, parent=PARENT, steps=STEPS, cutoffs=cuts,
                 heads=[gate.state_dict() for gate in variants]))
    profile["seconds"] = time.perf_counter()-start
    dual.bench.write_json(out/"train.json", profile)
    print("PAWR_REGRET_FIT_FROZEN", side, profile["calibration"], flush=True)


def prepare(project, side, out):
    exposed = [dual.retained_panel(project,side,i)[1] for i in (0,1)]
    for path in (old_root(project)/side/"fresh"/"manifest.npz",
                 project/"runs"/prev.EXPOSED_FRESH/side/"fresh"/"manifest.npz"):
        exposed.append(dual.bench.load_npz(path)["ids"])
    excluded = np.unique(np.concatenate(exposed))
    ids, rx, day = dual.previous.old.panel(project,side,seed=PANEL_SEED,exclude=excluded)
    rng = np.random.default_rng(PANEL_SEED+1)
    pick = np.sort(np.concatenate([rng.choice(np.flatnonzero(rx==k),60,replace=False) for k in np.unique(rx)]))
    selection = ids[pick], rx[pick], day[pick]
    if len(pick)!=300 or np.isin(selection[0],excluded).any():
        raise ValueError("Additional source-V packets must be previously unused in these experiments")
    folder = out/"fresh"
    folder.mkdir()
    dual.previous.old.prepare(project,side,folder,selection=selection)
    dual.bench.save_npz(folder/"manifest.npz",side=side,ids=selection[0],rx=selection[1],day=selection[2])
    print("PAWR_REGRET_FRESH_READY", side, flush=True)


def panel(project, side, out, name):
    if name == "fresh":
        folder = out/"fresh"
        saved = dual.bench.load_npz(folder/"manifest.npz")
        if str(saved["side"])!=side or len(saved["ids"])!=300 or len(np.unique(saved["ids"]))!=300:
            raise ValueError("Invalid new source-V manifest")
        return folder,saved["ids"],saved["rx"],saved["day"],None,None,None,None
    prev_name = "fresh" if name=="parent_fresh" else name
    folder,ids,rx,day,prior,d,g = prev.panel(project,side,old_root(project),prev_name)
    trace = dual.bench.load_npz(old_root(project)/side/side/f"{prev_name}.npz")
    if (str(trace["source"])!=side or str(trace["test"])!=side or tuple(trace["views"])!=SCENES
            or tuple(trace["modes"])!=(*prev.BRANCHES,*prev.route.MODES)
            or any(not np.array_equal(trace[key], value) for key,value in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
        raise ValueError("The frozen parent trace does not match the source-V manifest")
    p = trace["predictions"]
    if prev_name=="fresh":
        d,g=p[:,0],p[:,4]
        prior=np.stack((d if side=="wisig" else g,trace["fresh_native"][:,1]),axis=1)
    return folder,ids,rx,day,prior,d,g,p[:,6]


@torch.no_grad()
def predict(project, side, out, batch, name):
    paths, parent = source_parent(project, side)
    reader = dual.identity.reader(project,side)
    policy = torch.load(out/"policy.pt", map_location="cpu", weights_only=True)
    if policy["side"]!=side or policy["parent"]!=PARENT or policy["steps"]!=STEPS or not np.isfinite(policy["cutoffs"]).all():
        raise ValueError("Invalid frozen same-domain utility policy")
    variants = models()
    for gate, state in zip(variants, policy["heads"], strict=True):
        gate.load_state_dict(state,strict=True)
        gate.eval().requires_grad_(False)
    folder,ids,rx,day,prior,d,g,old = panel(project,side,out,name)
    if name=="fresh":
        control, amp, dose, limit = compact.teacher(project,side)
    predicted, scores, actions, anchors, conf = [], [], [], [], []
    for i, scene in enumerate(SCENES):
        w = dual.bench.load_npz(folder/f"{scene}.npz")
        if (str(w["side"])!=side or str(w["scene"])!=scene or any(
                not np.array_equal(w[key], value) for key,value in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Input panel differs from the declared manifest")
        parts=[]
        for j in range(0,len(ids),batch):
            y=dual.io.arr_tensor(w["raw"][j:j+batch],"cuda:0")
            p,mid=paths(y)
            c,features,ix,margin=model.proposals(y,p,mid,parent)
            values=model.utilities(variants,features)
            k=model.select(values,policy["cutoffs"])
            logits = [reader(c[:,n]) for n in range(c.shape[1])]
            if not all(t.shape==(len(y),dual.identity.CLASSES_PER_SIDE[side]) and bool(t.isfinite().all()) for t in logits):
                raise ValueError("Frozen recognition head returned invalid predictions")
            pred=torch.stack([t.argmax(1) for t in logits],1)
            rows = torch.cat((pred,pred.gather(1,k)),1)
            if name=="fresh":
                native_ix=ix.ne(0 if side=="wisig" else 1).long()
                ref=compact.forward(control,amp,dose,limit,y)
                rows=torch.cat((pred.gather(1,native_ix[:,None]),reader(ref).argmax(1)[:,None],rows),1)
            parts.append(tuple(np.asarray(x.tolist(), dtype=dtype) for x,dtype in
                         ((rows.T,np.int16),(torch.stack(values).transpose(1,2),np.float32),
                          (k.T,np.int8),(ix,np.int8),(margin,np.float32))))
        pr,s,k,ix,m = (np.concatenate(xs,axis=-1) for xs in zip(*parts,strict=True))
        if prior is not None:
            if (not np.array_equal(pr[0],old[i]) or not np.array_equal(np.where(ix==0,pr[0],pr[1]),d[i])
                    or not np.array_equal(np.where(ix==1,pr[0],pr[1]),g[i])):
                raise ValueError(f"Frozen endpoint or category-preservation replay changed on {scene}")
            pr = np.concatenate((prior[i],pr),axis=0)
        predicted.append(pr)
        scores.append(s)
        actions.append(k)
        anchors.append(ix)
        conf.append(m)
        print("PAWR_REGRET_PREDICTED",side,name,scene,len(ids),flush=True)
    dual.bench.save_npz(out/f"{name}.npz",side=side,panel=name,ids=ids,rx=rx,day=day,views=SCENES,modes=ALL_ROWS,
                       predictions=np.stack(predicted),utility=np.stack(scores),choice=np.stack(actions),
                       anchor=np.stack(anchors),margin=np.stack(conf))
    print("PAWR_REGRET_PREDICTION_FROZEN",side,name,flush=True)


def supported(best, k, reference, n):
    active = np.zeros(best.shape,dtype=bool)
    chosen = np.argsort(-best.ravel(),kind="stable")[:n]
    active.ravel()[chosen]=True
    return active, np.where(active,k,reference)


def statistics(correct, utility, k, anchors, margin, rx):
    parent=correct[:,2]
    native=correct[:,0]
    pawr=correct[:,1]
    mask=np.ones_like(parent[1:])
    pair=dual.packet.pair_summary
    rows={}
    for i,name in enumerate(ALL_ROWS):
        v=correct[:,i]
        rows[name]=dict(correct=v.sum(-1).tolist(),native=pair(v[1:],native[1:],mask,rx),
                        pawr=pair(v[1:],pawr[1:],mask,rx),parent=pair(v[1:],parent[1:],mask,rx),
                        low_urban=pair(v[-1:],native[-1:],mask[-1:],rx))
        if name in model.MODES:
            action=k[:,model.MODES.index(name)]
            rows[name]["coverage"]=np.bincount(action[1:].ravel(),minlength=4).tolist()
            rows[name]["clean_edits"]=int((action[0]!=0).sum())
    c=correct[1:,2:6]
    ref=parent[1:]
    coverage={}
    for mode,j,lo,hi in (("signed",0,0,3),("risk",1,0,3),("risk_full",1,0,1),("risk_amplitude",1,1,3)):
        a=utility[1:,j,lo:hi]
        best=a.max(1)
        index=a.argmax(1)+lo+1
        value=np.take_along_axis(c,index[:,None,:],axis=1).squeeze(1)
        series={}
        for rate in RATE:
            n=max(1,int(rate*ref.size))
            support, resolved=supported(best,value,ref,n)
            comparator_scores=a[:,0] if lo else -margin[1:]
            comparator_value=c[:,lo+1]
            _, comparator=supported(comparator_scores,comparator_value,ref,n)
            series[str(rate)] = dict(n=n,learned=pair(resolved,ref,mask,rx),control=pair(comparator,ref,mask,rx),
                                     selected={str(t):int(((index==t)&support).sum()) for t in range(lo+1,hi+1)})
        coverage[mode]=series
    return dict(rows=rows,coverage_curve=coverage,anchor_counts=np.bincount(anchors[1:].ravel(),minlength=2).tolist(),
                oracle_endpoints=correct[:,2:4].any(1).sum(-1).tolist(),
                oracle_all=correct[:,2:6].any(1).sum(-1).tolist())


def score(project,side,out):
    data=[]
    for name in PANELS:
        _,ids,rx,day,prior,_,_,old=panel(project,side,out,name)
        z=dual.bench.load_npz(out/f"{name}.npz")
        p,u,k,anchor,m=z["predictions"],z["utility"],z["choice"],z["anchor"],z["margin"]
        if (str(z["side"])!=side or str(z["panel"])!=name or tuple(z["views"])!=SCENES or tuple(z["modes"])!=ALL_ROWS
                or p.shape!=(7,len(ALL_ROWS),len(ids)) or u.shape!=(7,2,3,len(ids))
                or k.shape!=(7,len(model.MODES),len(ids)) or anchor.shape!=(7,len(ids)) or m.shape!=anchor.shape
                or p.min()<0 or p.max()>=dual.identity.CLASSES_PER_SIDE[side]
                or k.min()<0 or k.max()>3 or anchor.min()<0 or anchor.max()>1
                or not np.isfinite(u).all() or not np.isfinite(m).all()
                or any(not np.array_equal(z[key], value) for key,value in zip(("ids","rx","day"),(ids,rx,day),strict=True))
                or not np.array_equal(p[:,6:],np.take_along_axis(p[:,2:6],k,axis=1))
                or (prior is not None and (not np.array_equal(p[:,:2],prior) or not np.array_equal(p[:,2],old)))):
            raise ValueError("Complete frozen predictions and matched references must precede truth access")
        if any(np.intersect1d(ids, previous[0]).size for previous in data):
            raise ValueError("Source-V panels overlap")
        data.append((ids,rx,p,u,k,anchor,m))
    blocks=[]
    for ids,rx,p,u,k,anchor,m in data:
        truth=dual.identity.source_truth(project,side,ids,rx)
        blocks.append((p==truth[None,None,:],u,k,anchor,m,rx))
    def merge(records):
        return statistics(*(np.concatenate(z,axis=-1) for z in zip(*records,strict=True)))
    result=dict(side=side,views=SCENES,previous=merge(blocks[:3]),fresh=merge(blocks[-1:]),all=merge(blocks),
                panels={n:merge((b,)) for n,b in zip(PANELS,blocks,strict=True)})
    dual.bench.write_json(out/"scores.json",result)
    print("PAWR_REGRET_TRUTH_LAST",side,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","prepare","predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=24)
    a=p.parse_args()
    out=a.root/a.side
    if a.stage=="predict":
        if a.panel is None:
            p.error("predict requires --panel")
        predict(a.project,a.side,out,a.batch,a.panel)
    elif a.stage=="fit":
        fit(a.project,a.side,out,a.batch)
    elif a.stage=="prepare":
        prepare(a.project,a.side,out)
    else:
        score(a.project,a.side,out)


if __name__=="__main__":
    main()
