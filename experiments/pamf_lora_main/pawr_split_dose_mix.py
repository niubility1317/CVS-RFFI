"""Train source-separated selection between controlled-dose local corrections."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_equal_dose as equal


short, eq, study, dual, prior = equal.short, equal.eq, equal.study, equal.dual, equal.prior
op, audit, policy, previous, compact = short.op, short.audit, short.policy, short.previous, short.compact
SCENES, PANELS, RATES = short.SCENES, short.PANELS, short.RATES
PARENT = "20261211-phase1-pawr-dual-path-equal-dose-lora-wisig-s2026121393-r01"
SHORT = equal.PARENT
SEED, PANEL_SEED = 2026121401, 2026121405
MODES = ("balanced", "protected")
BASE = (*audit.BASE, "matched_shortlist5", "amplitude_full", "phase_reverse_full")
NAMES = tuple(f"{mode}_{r:.2f}" for mode in MODES for r in RATES)
LABELS = ("donor_amplitude", "received_phase_reverse")
RANK_STEPS = 1800


def partitions(bank, held):
    raw = bank["source_group_rows"]
    groups = np.asarray(raw.tolist() if torch.is_tensor(raw) else raw)
    keys = np.unique(groups)
    rng = np.random.default_rng(SEED)
    sizes = (1200, 900, 360)
    train, adopt, calibrate = [], [], []
    a, b, c = (n//len(keys) for n in sizes)
    for key in keys:
        eligible = np.setdiff1d(np.flatnonzero(groups == key), held, assume_unique=True)
        draw = rng.choice(eligible, a+b+c, replace=False)
        train.append(draw[:a])
        adopt.append(draw[a:a+b])
        calibrate.append(draw[a+b:])
    rows = tuple(np.concatenate(k) for k in (train, adopt, calibrate))
    if tuple(map(len, rows)) != sizes or len(np.unique(np.concatenate(rows))) != sum(sizes):
        raise ValueError("The ranking, adoption and calibration bank roles overlap or have wrong counts")
    return rows


def describe(y, endpoints, anchors):
    width = 32 if y.shape[-1] == 256 else 128
    idx = torch.arange(len(y), device=y.device)
    ref = endpoints[idx, anchors]
    scale = eq.power(y).sqrt().clamp_min(1e-7)[:, None]
    g, phase, agreement, _ = eq.local.local_alignment(endpoints, width, 0)
    local_g, local_phase = g[idx, anchors], phase[idx, anchors]
    active = ((ref.abs() > .06*scale) & (y.abs() > .06*scale)
              & (local_g.abs() > 1e-6) & (local_phase.abs() > 1e-6))
    proposed, support = eq.signed_actions(y, ref, local_g, local_phase, active, width)
    origins = (eq.ACTIONS.index(LABELS[0]), eq.ACTIONS.index(LABELS[1]))
    waves = torch.cat((ref[:, None], proposed[:, origins]), 1)
    raw = eq.local.evidence(y, waves)
    first = raw[:, :1].expand_as(raw)
    seq = torch.cat((first, raw-first), 2)
    iq = torch.cat((seq.mean(-1), seq.std(-1, correction=0), seq.amax(-1), seq.amin(-1)), 2)
    physical = short.model.delay_summary(endpoints) if width == 32 else short.model.phase_summary(endpoints)
    physics = torch.cat((physical[idx, anchors], physical[idx, 1-anchors]-physical[idx, anchors]), 1)
    ref_context = torch.cat((iq[:, 0], physics), 1)
    input_context = torch.cat((iq[:, 1:], physics[:, None].expand(-1, 2, -1)), 2)
    move = (waves[:, 1:]-ref[:, None])/scale[:, None]
    coh = agreement[idx, anchors].mean(1)
    support_fraction = support.float().mean(1)
    aux = torch.stack((coh[:, None].expand(-1, 2), support_fraction[:, None].expand(-1, 2),
        eq.power(move).sqrt(), move.abs().amax(-1), move.real.abs().mean(-1), move.imag.abs().mean(-1)), 2)
    features = torch.cat((input_context, aux), 2)
    return waves, features, ref_context, support.any(1)


def observations(y, paths, parent):
    endpoints, middle = paths(y)
    anchors = study.parent_index(y, endpoints, middle, parent)
    return endpoints, anchors, *describe(y, endpoints, anchors)


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(354), nn.Linear(354, 96), nn.SiLU(),
                                 nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, f):
        sides = f.flip(1)
        return self.net(torch.cat((f, f-sides, sides), 2))


def choose(logits):
    prob = (logits[..., :3]-logits.new_tensor((2.,1.,4.)).log()).softmax(-1)
    up, harm = prob[..., 2], prob[..., 0]
    return torch.stack(((up-harm).argmax(1), (up-2.5*harm).argmax(1)), 1)


@torch.no_grad()
def cache(project, side, paths, parent, teacher, bank, rows, batch):
    classes = dual.identity.CLASSES_PER_SIDE[side]
    pseudo = torch.cat([teacher(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)])
    data = []
    for view, packet in enumerate(prior.prev.source_views(project, side, bank, rows)):
        for i in range(0, len(rows), batch):
            y = packet[i:i+batch].cuda()
            _, anchor, waves, f, x, support = observations(y, paths, parent)
            z = study.classified(teacher, waves, batch, classes)
            hit, _, margin, weight = policy.targets(pseudo[i:i+batch], z, torch.zeros_like(anchor))
            data.append(tuple(t.cpu() for t in (f, x, hit, margin, weight, support,
                                                 torch.full_like(support, view == 0))))
        print("PAWR_DOSE_MIX_U_CACHE", side, view, len(rows), flush=True)
    result = tuple(torch.cat(v) for v in zip(*data, strict=True))
    if not all(bool(v.isfinite().all()) for v in result):
        raise ValueError("Nonfinite candidate evidence")
    return result


def fit_rank(model, data, side):
    f, _, hit, margin, weight, support, _ = data
    delta = hit[:, 1:].long()-hit[:, :1].long()
    gap = (margin[:, 1:]-margin[:, :1])*.5
    optim = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=.002)
    rng = torch.Generator().manual_seed(SEED)
    eligible = torch.where(support)[0]
    rare = torch.where(support & (delta != 0).any(1))[0]
    if not len(eligible):
        raise ValueError("No editable waveforms for ranking")
    for step in range(1, RANK_STEPS+1):
        ix = eligible[torch.randint(len(eligible), (48 if len(rare) else 64,), generator=rng)]
        if len(rare):
            ix = torch.cat((ix, rare[torch.randint(len(rare), (16,), generator=rng)]))
            p = .75+.25*len(eligible)*(delta[ix] != 0).any(1)/len(rare)
            rw = (weight[ix]/p).cuda()
        else:
            rw = weight[ix].cuda()
        z = model(f[ix].cuda())
        labels = delta[ix].cuda()
        loss = F.cross_entropy(z[..., :3].transpose(1,2), labels+1, reduction="none",
                               weight=z.new_tensor((2.,1.,4.))).mean(1)
        n = F.smooth_l1_loss(z[..., 3].tanh(), gap[ix].cuda(), reduction="none").mean(1)
        losses = loss+.35*n
        order = (labels[:,0]-labels[:,1]).sign()
        p = z[..., 2]-z[..., 0]
        preference = F.softplus(-order*(p[:,0]-p[:,1]))*(order != 0)
        err = ((losses+.40*preference)*rw).sum()/rw.sum()
        dual.step_update(err, optim, list(model.parameters()))
        optim.step()
        if step in (1,600,1200,RANK_STEPS):
            print("PAWR_DOSE_MIX_RANK", side, step, float(err.detach()), flush=True)
    model.eval().requires_grad_(False)
    return {name:dict(gain=int((delta[:, j] > 0).sum()), harm=int((delta[:, j] < 0).sum()))
            for j, name in enumerate(LABELS)}


@torch.no_grad()
def gate_data(model, data, batch):
    f, x, hit, _, weight, support, clean = data
    actions = torch.cat([choose(model(ff.cuda())).cpu() for ff in f.split(batch)])
    idx = torch.arange(len(f))
    return [(f[idx, a], x, torch.stack((hit[:, 0], hit[idx,a+1]), 1), clean, weight, support)
            for a in actions.T]


def fit(project, side, out, batch):
    start = time.perf_counter()
    paths, parent = prior.source_parent(project, side)
    teacher = dual.identity.reader(project, side)
    study.smoke(paths, parent, teacher, side)
    bank, _, held = compact.source(project, side)
    train, adopt, cal = partitions(bank, held)
    torch.manual_seed(SEED)
    ranker = Rank().cuda()
    support = fit_rank(ranker, cache(project,side,paths,parent,teacher,bank,train,batch),side)
    adopt_data = gate_data(ranker,cache(project,side,paths,parent,teacher,bank,adopt,batch),batch)
    gates = [op.Opportunity().cuda() for _ in MODES]
    for g, x, key in zip(gates,adopt_data,MODES,strict=True):
        short.fit_gate(g,x,side,key)
    del adopt_data
    source_cal = gate_data(ranker,cache(project,side,paths,parent,teacher,bank,cal,batch),batch)
    cut, penalty, profile = zip(*(short.threshold(g,x,len(cal)) for g,x in zip(gates,source_cal,strict=True)),strict=True)
    compact.save(out/"mix.pt",dict(side=side,modes=MODES,parent=PARENT,state=ranker.state_dict(),
        gates=[g.state_dict() for g in gates],cut=torch.stack(cut),penalty=penalty))
    dual.bench.write_json(out/"fit.json",dict(side=side,packets=[len(train),len(adopt),len(cal)],support=support,
        calibration=dict(zip(MODES,profile,strict=True)),seconds=time.perf_counter()-start))
    print("PAWR_DOSE_MIX_POLICY_FROZEN",side,flush=True)


def prepare(project, side, out):
    root = project/"runs"
    used = (root/previous.old.ORACLE_RUN/side/"fresh",
            *[root/run/side/p for run in (previous.previous,audit.CONTINUATION,audit.FOCUSED,
                                         op.PARENT,short.OP_RUN,SHORT,PARENT) for p in PANELS])
    study.prepare_panel(project,side,out/"hold0",PANEL_SEED,used)
    study.prepare_panel(project,side,out/"hold1",PANEL_SEED+2,(*used,out/"hold0"))
    print("PAWR_SPLIT_HELD_READY",side,flush=True)


class Recovery(nn.Module):
    """Return the selected equal-dose waveform from an IQ-only input."""
    def __init__(self, paths, parent, rank, gates, cut, penalty, mode, rate):
        super().__init__()
        self.paths, self.parent, self.rank = paths, parent, rank
        self.gates = nn.ModuleList(gates)
        self.mode, self.rate = MODES.index(mode), RATES.index(rate)
        self.register_buffer("cut", torch.as_tensor(cut))
        self.register_buffer("penalty", torch.as_tensor(penalty))

    def actions(self, y):
        e, anchor, waves, f, x, support = observations(y, self.paths, self.parent)
        k = choose(self.rank(f))
        ptr = torch.arange(len(y), device=y.device)
        scores = []
        for j, gate in enumerate(self.gates):
            value, clean = op.risk(gate(f[ptr,k[:,j]],x))
            scores.append(value-self.penalty[j]*clean)
        v = torch.stack(scores,1)
        edit = (v[:,:,None] > self.cut) & support[:,None,None]
        return e, anchor, waves, k, v, edit, support

    def forward(self, y):
        _, _, waves, picks, _, edit, _ = self.actions(y)
        k = torch.where(edit[:,self.mode,self.rate], picks[:,self.mode]+1, 0)
        return waves[torch.arange(len(y),device=y.device),k]


def read(project,side,out):
    paths,parent,legacy = short.source_models(project,side)
    old = torch.load(project/"runs"/SHORT/side/"shortlist.pt",map_location="cpu",weights_only=True)
    new = torch.load(out/"mix.pt",map_location="cpu",weights_only=True)
    if (old["side"] != side or old["parent"] != short.OP_RUN or tuple(old["modes"]) != short.MODES
            or new["side"] != side or new["parent"] != PARENT or tuple(new["modes"]) != MODES):
        raise ValueError("Expected the registered single-domain recovery and selector")
    old_rank = short.RelativeRank().cuda()
    old_rank.load_state_dict(old["ranker"],strict=True)
    old_gates = [op.Opportunity().cuda() for _ in short.MODES]
    for g,z in zip(old_gates,old["gates"],strict=True):
        g.load_state_dict(z,strict=True)
    control = short.Recovery(paths,parent,legacy,old_rank,old_gates,old["cut"],old["penalty"],
                             "protected5",.05).cuda().eval()
    model = Rank().cuda().eval()
    model.load_state_dict(new["state"],strict=True)
    gates = [op.Opportunity().cuda().eval() for _ in MODES]
    for g,z in zip(gates,new["gates"],strict=True):
        g.load_state_dict(z,strict=True)
    recovery = Recovery(paths,parent,model,gates,new["cut"],new["penalty"],"protected",.05).cuda().eval()
    return control, recovery


@torch.no_grad()
def predict(project,side,out,panel,batch):
    control,recovery = read(project,side,out)
    reader = dual.identity.reader(project,side)
    native,amp,dose,limit = compact.teacher(project,side)
    folder,ids,rx,day,_ = study.panel(project,side,out,panel)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    parts = []
    for view in SCENES:
        raw = audit.wave_view(folder,side,view,ids,rx,day)
        rows = []
        for i in range(0,len(ids),batch):
            y = dual.io.arr_tensor(raw[i:i+batch],"cuda:0")
            e,anchor,waves,k,v,edit,support = recovery.actions(y)
            controls = torch.stack((e[:,0 if side=="wisig" else 1],compact.forward(native,amp,dose,limit,y),
                                    waves[:,0],control(y),waves[:,1],waves[:,2]),1)
            tx = study.classified(reader,controls,batch,classes).argmax(2)
            rows.append(tuple(np.asarray(t.tolist(),dtype=d) for t,d in
                ((tx.T,np.int16),(v.T,np.float32),(edit.flatten(1).T,bool),(k.T,np.int8),(support,bool),(anchor,np.int8))))
        parts.append(tuple(np.concatenate(v,axis=-1) for v in zip(*rows,strict=True)))
        print("PAWR_DOSE_MIX_PREDICTED",side,panel,view,flush=True)
    pred,v,edit,k,support,anchor = (np.stack(v) for v in zip(*parts,strict=True))
    dual.bench.save_npz(out/f"{panel}-policy.npz",side=side,panel=panel,ids=ids,rx=rx,day=day,views=SCENES,
        names=NAMES,base=BASE,pred=pred,value=v,use=edit,picked=k,support=support,anchor=anchor)
    print("PAWR_DOSE_MIX_PREDICTIONS_FROZEN",side,panel,flush=True)


def summary(p,v,use,k,support,anchor,rx):
    base = dict(zip(BASE,p.sum(2).T.tolist(),strict=True))
    ref=p[:,2]
    mask=np.ones_like(ref[1:])
    deploy,coverage = {},{}
    for i,mode in enumerate(MODES):
        q=np.take_along_axis(p[:,4:6],k[:,i:i+1],1).squeeze(1)
        coverage[mode]=short.matched_edits(v[1:,i],q[1:],ref[1:],support[1:],rx)
        for j,rate in enumerate(RATES):
            edit=use[:,i*len(RATES)+j]
            result=np.where(edit,q,ref)
            out=dict(correct=result.sum(1).tolist(),clean_edits=int(edit[0].sum()),
                     **short.effect(q[1:],ref[1:],edit[1:]))
            for z,name in enumerate(BASE):
                out[name]=dual.packet.pair_summary(result[1:],p[1:,z],mask,rx)
            out["actions"]={action:short.effect(q[1:],ref[1:],(edit&(k[:,i]==o))[1:])
                            for o,action in enumerate(LABELS)}
            amp=edit & (k[:,i]==0)
            out["donor_by_reference"]={label:short.effect(q[1:],ref[1:],(amp&(anchor==a))[1:])
                                       for a,label in enumerate(("dura","gain"))}
            deploy[f"{mode}_{rate:.2f}"]=out
    return dict(baselines=base,coverage=coverage,policies=deploy)


def score(project,side,out):
    ready=[]
    for panel in PANELS:
        _,ids,rx,day,_=study.panel(project,side,out,panel)
        d=dual.bench.load_npz(out/f"{panel}-policy.npz")
        p,v,use,k,support,a=(d[j] for j in ("pred","value","use","picked","support","anchor"))
        shape=(7,len(MODES),len(ids))
        if (str(d["side"])!=side or str(d["panel"])!=panel or tuple(d["views"])!=SCENES
                or tuple(d["names"])!=NAMES or tuple(d["base"])!=BASE or p.shape!=(7,len(BASE),len(ids))
                or v.shape!=shape or k.shape!=shape or use.shape!=(7,len(NAMES),len(ids))
                or support.shape!=(7,len(ids)) or a.shape!=support.shape or k.min()<0 or k.max()>1
                or a.min()<0 or a.max()>1 or not np.isfinite(v).all()
                or p.min()<0 or p.max()>=dual.identity.CLASSES_PER_SIDE[side]
                or np.any(use&~support[:,None]) or any(not np.array_equal(d[q],x)
                    for q,x in zip(("ids","rx","day"),(ids,rx,day),strict=True))
                or (ready and np.intersect1d(ready[0][0],ids).size)):
            raise ValueError("Every complete source panel must precede scoring")
        ready.append((ids,rx,p,v,use,k,support,a))
    rows=[]
    for ids,rx,p,v,use,k,support,a in ready:
        tx=dual.identity.source_truth(project,side,ids,rx)
        rows.append((p==tx[None,None],v,use,k,support,a,rx))
    panels=dict(zip(PANELS,[summary(*t) for t in rows],strict=True))
    total=summary(*(np.concatenate(t,axis=-1) for t in zip(*rows,strict=True)))
    formal={name:all(r[b]["ci95_pp"][0]>0 and all(x["policies"][name][b]["net"]>0
           and x["policies"][name]["edits"]>0 and x["policies"][name]["correct"][0]>=x["baselines"][b][0]
           for x in panels.values()) for b in BASE[:2]) for name,r in total["policies"].items()}
    dual.bench.write_json(out/"scores.json",dict(side=side,combined=total,panels=panels,formal=formal))
    print("PAWR_DOSE_MIX_TRUTH_LAST",side,formal,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","prepare","predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.side
    if a.stage=="fit":
        fit(a.project,a.side,out,a.batch)
    elif a.stage=="prepare":
        prepare(a.project,a.side,out)
    elif a.stage=="score":
        score(a.project,a.side,out)
    elif a.panel:
        predict(a.project,a.side,out,a.panel,a.batch)
    else:
        p.error("predict requires a panel")


if __name__=="__main__":
    main()
