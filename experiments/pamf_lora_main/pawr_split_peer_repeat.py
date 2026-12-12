"""Frozen external-cohort replay of the cross-frame weak-transfer method, no fitting."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import pawr_split_weak_transfer as weak


q,base = weak.q, weak.base
PARENT = "20261212-phase1-pawr-weak-transfer-lora-wisig-s2026121943-r01"
TAG = "PAWR_PEER_REPEAT"
SEED = 2026121963
NAMES = ("native","pawr","reference","joint","only_d","only_g","equal_d","equal_g",
         "whole_d","whole_g","without_peer","selected_base_only")
TESTS = ("peer_50","peer_20","peer_all")


def cohorts(project,side):
    bank,train,joined,fit,old = weak.roles(project,side)
    exclude = set(bank["physical_u_rows"][train].tolist()) | set(joined["physical_u_rows"][fit].tolist())
    for h,r in old:
        exclude.update(h["physical_u_rows"][r].tolist())
    adoption,cg = q.ratio.adoption,q.cg
    opportunity = q.ratio.residual.symmetric.opportunity
    first = ((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),(cg.profile.SIZES,cg.profile.SEED))
    draws = [(adoption,()),(cg,first),(opportunity,(*first,(cg.SIZES,cg.SEED)))]
    groups=[]
    for exp,prior in draws:
        size = len(exp.SIZES)
        h,panels = adoption.source(project,side,sizes=exp.SIZES,seed=exp.SEED,
                                   exclude_adoption=exp is not adoption,exclude_partitions=prior,
                                   selected_roles=(size-2,size-1))
        for group in panels:
            ids = set(h["physical_u_rows"][group].tolist())
            if len(ids)!=450 or exclude.intersection(ids):
                raise ValueError("Replay intersects current fitting, calibration, held or another replay group")
            exclude.update(ids)
            groups.append((h,group,exp.SEED))
    return groups


def fresh_views(project,side,bank,rows,group):
    """Keep source hardware and input contract, replace only the disturbance draw and scene permutation."""
    replay = q.prior.prev.replay
    names = q.dual.bench.SCENES
    ids = bank["physical_u_rows"]
    receivers = bank["source_group_rows"]
    x = bank["clean"][rows.tolist()]
    if len(x)%3:
        raise ValueError("Expected a balanced mixed channel draw")
    mode = np.random.default_rng(SEED+group).permutation(np.tile(np.arange(3),len(x)//3))
    sim = replay.archive_channel(project/"releases"/replay.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py") if side=="wisig" else None
    yield x
    for k in (1,4):
        values = []
        for j,i in enumerate(rows.tolist()):
            packet = np.asarray(x[j].tolist(),dtype=np.complex64)
            session = 'source-u-'+str(int(receivers[i]))
            scenario = names[int(mode[j])+k]
            physical = int(ids[i])
            if side=="wisig":
                y,_ = replay.replay_wisig(packet,session,'fit',f'peer-replay-{SEED}-{physical}',scenario,sim)
            else:
                # The existing replay API uses an integer row solely as the deterministic draw key.
                y,_ = replay.replay_lora(packet,session,196300000+physical,scenario)
            values.append(np.asarray(y,dtype=np.complex64))
        yield q.dual.io.arr_tensor(np.stack(values),"cpu")


def load(project,side):
    paths,parent = q.prior.source_parent(project,side)
    timer = weak.load_time(project,side)
    folder = project/"runs"/PARENT/side
    nets = nn.ModuleDict()
    for k,build in zip(weak.BRANCHES,(weak.TimeIncrement,weak.FrequencyIncrement),strict=True):
        data = torch.load(folder/(k+"-increments.pt"),map_location="cpu",weights_only=True)
        if data["side"]!=side or data["name"]!=k or data["steps"]!=weak.STEPS:
            raise ValueError("Expected own-domain frozen 1943 adapter pair")
        pair = nn.ModuleList((build(),build()))
        pair.load_state_dict(data["state"],strict=True)
        nets[k] = pair
    gate = torch.load(folder/"iq-utility.pt",map_location="cpu",weights_only=True)
    if (gate["side"]!=side or gate["steps"]!=weak.RANK_STEPS or tuple(gate["modes"])!=weak.MODES or
        tuple(gate["rates"])!=weak.RATES or tuple(gate["doses"])!=weak.DOSES):
        raise ValueError("Wrong frozen IQ gate contract")
    utility=weak.Utility(gate["mean"].numel())
    utility.load_state_dict(gate["state"],strict=True)
    cut = gate["cut"][:,weak.MODES.index("peer")]
    if cut.shape!=(2,) or not bool(cut.isfinite().all() and cut[0]>=cut[1]):
        raise ValueError("Missing preexisting coverage cut")
    stack = paths,timer,parent,nets.cuda().eval().requires_grad_(False)
    ranking = utility.cuda().eval().requires_grad_(False),gate["mean"].cuda(),gate["scale"].cuda(),cut.cuda()
    return stack,ranking


def observations(y,stack,ranking):
    ref,idx,single,wave,f,valid,lag = weak.observe(y,*stack)
    utility,mu,sd,cut = ranking
    j = weak.MODES.index("peer")
    no = weak.MODES.index("transfer")
    value = weak.scores(utility(((f-mu)/sd).clamp(-8.,8.)))[:,j]
    allow = valid[:,j].any(1)
    masks = torch.stack((allow&(value>=cut[1]),allow&(value>=cut[0]),allow),1)
    if not bool(value.isfinite().all()):
        raise ValueError("Invalid IQ utility estimate")
    return single[:,:2],ref,idx,wave[:,j],wave[:,no,0],masks,(valid[:,j]==valid[:,no]).all(1)


def paired_counts(a,b):
    v = a.to(torch.int32)-b.to(torch.int32)
    if v.ndim!=2 or v.shape[0] not in (1,2):
        raise ValueError("Expected 1 or 2 views of the same physical rows")
    s = v.sum(0).long()
    hist = torch.bincount(s+2,minlength=5)
    return dict(delta=int(v.sum()),recover=int((v>0).sum()),harm=int((v<0).sum()),hist=hist.tolist())


def report(trials,side,which):
    # The same held physical order is retained for both disturbed draws, including
    # whole-branch ablations under the frozen schedule on every observed packet.
    x,idx,adopt,matched = [torch.stack(items) for items in zip(*trials,strict=True)]
    raw_d,raw_g,pawr,ref,joint,d,g,dm,gm,one_d,one_g,plain = x.unbind(2)
    native = raw_d if side=="wisig" else raw_g
    mask = adopt[:,:,which]
    apply = lambda z: torch.where(mask,z,ref)
    main = apply(joint)
    values = (native,pawr,ref,main,apply(d),apply(g),apply(dm),apply(gm),
              torch.where(mask,one_d,raw_d),torch.where(mask,one_g,raw_g),apply(plain),
              torch.where(mask,torch.where(idx==0,dm,gm),ref))
    counts = {key:int(a.sum()) for key,a in zip(NAMES,values,strict=True)}
    effects = {key:paired_counts(main,a) for key,a in zip(NAMES,values,strict=True) if key!="joint"}
    return dict(rows=main.numel(),writes=int(mask.sum()),reference_usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
        counts=counts,comparisons=effects,unmatched_plain=int((mask&~matched).sum()),
        exclusive=int((main&~ref&~dm&~gm).sum()),missed=int((mask&~main&(ref|dm|gm)).sum()))


@torch.no_grad()
def test(group,project,side,bank,rows,stack,ranking,reader,control,batch):
    x = bank["clean"][rows.tolist()]
    anchor = torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    views = []
    for v,signals in enumerate(fresh_views(project,side,bank,rows,group)):
        parts = []
        for i in range(0,len(signals),batch):
            y = signals[i:i+batch].cuda()
            original,ref,idx,wave,plain,masks,same = observations(y,stack,ranking)
            fixed = q.compact.forward(*control,y)
            all_iq = torch.cat((original,fixed[:,None],ref[:,None],wave,plain[:,None]),1)
            logits = q.study.classified(reader,all_iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit = logits.argmax(2)==anchor[i:i+len(y),None]
            if not torch.equal(hit[:,3],hit.gather(1,idx[:,None]).flatten()):
                raise ValueError("Original endpoint and selected reference disagree")
            parts.append(tuple(a.cpu() for a in (hit,idx,masks,same)))
        views.append(base.parent.pack_cache(parts))
        print(TAG+"_VIEW",side,group,v,len(signals),flush=True)
    return {tag:{name:report(part,side,k) for k,name in enumerate(TESTS)}
            for tag,part in (("clean",views[:1]),("suburban",views[1:2]),("urban",views[2:]),("disturbed",views[1:]))}


@torch.no_grad()
def run(project,side,out):
    start = time.perf_counter()
    stack,ranking = load(project,side)
    reader = q.dual.identity.reader(project,side)
    control = q.compact.teacher(project,side)
    torch.manual_seed(SEED)
    weak.smoke(side,*stack[:3])
    y = torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    z = observations(y,stack,ranking)
    if z[3].shape!=(2,7,y.shape[-1]) or not bool(reader(z[3][:,0]).isfinite().all()):
        raise ValueError("Frozen no-query candidate smoke failed")
    groups = cohorts(project,side)
    print(TAG+"_FROZEN",side,len(groups),ranking[-1].tolist(),flush=True)
    panels=[]
    for i,(h,r,origin) in enumerate(groups):
        stats=test(i,project,side,h,r,stack,ranking,reader,control,40 if side=="wisig" else 8)
        panels.append(dict(origin=origin,results=stats))
        q.dual.bench.write_json(out/f"group-{i}.json",panels[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,draw=SEED,hold=[len(r) for h,r,o in groups],
        thresholds=ranking[-1].tolist(),primary=TESTS[0],panels=panels,elapsed_seconds=time.perf_counter()-start,
        claim="Training-disjoint earlier source U records with fresh channel draws, frozen source pseudo-class agreement."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if list(out.glob("*.json")):
        raise FileExistsError("Existing peer group files")
    run(args.project,args.side,out)
