"""Energy-matched radial transfer on the waveform chosen by the 2013 packet comparator."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_signed_frames as s

f, j, u, weak, q, rms = s.f, s.j, s.u, s.weak, s.q, s.rms
SEED = 2026122043
TAG = "PAWR_COMPLEMENTARY_ENVELOPE"
PRIMARY = "complement"
MODES = ("direct","equal","complement","no_peer","shallow")
FIELDS = ("radial_12_plus", "peer_radial_12_plus")
DOSE = .012
RATIO = .35


def align(src, proposal, ref):
    """Transport the relative in-phase gain. No complex-phase transplant."""
    ratio = ((proposal-src)*src.conj()).real / src.abs().square().clamp_min(1e-10)
    moved = ratio * ref[:,None]
    level = rms(moved)
    return moved / level.clamp_min(1e-8)[...,None],level.amin(1)>1e-7


def orthogonal(parts, choice, strength):
    # All operations use the learned packet choice. Exchanging both branches and
    # their indices leaves the joint waveform unchanged.
    own,other = u.at(parts,choice),u.at(parts,1-choice)
    p = (own.conj()*other).real.mean(-1).clamp(-1.,1.)
    weight = 1.-strength*p
    first = own * weight[:,None]
    second = strength*other
    combined = rms(first+second).clamp_min(1e-7)
    dz = torch.stack((first,second),1) / combined[:,None,None]
    return torch.where(choice[:,None,None]==0,dz,dz.flip(1)),p


def candidates(menu, idx, eligible):
    pair = menu[:,:2,0]
    ref = u.at(pair,idx)
    waves,ok = s.shapes(menu)
    fields = [waves[:,:,s.ARMS.index(key)] for key in FIELDS]
    (plain,v0),(peer,v1) = [align(pair,z,ref) for z in fields]
    separate,p = orthogonal(peer,idx,RATIO)
    no_peer,_ = orthogonal(plain,idx,RATIO)
    average = peer.mean(1)
    average_size = rms(average)
    avg = average / average_size.clamp_min(.15)[:,None]
    own = u.at(peer,idx)
    total = separate.sum(1)
    edits = torch.stack((own,avg,total,no_peer.sum(1),.25*total),1)
    amplitude = DOSE * rms(ref)
    shifts = edits*amplitude[:,None,None]
    # Reject a whole packet for *all* variants if a folded radial field could flip phase.
    newdot = ((ref[:,None]+shifts)*ref[:,None].conj()).real
    positive = newdot.amin((1,2))>=0
    good = eligible & ok.all(1) & v0 & v1 & (average_size>.15) & positive
    shifts = shifts*good[:,None,None]
    requested = amplitude[:,None]*good[:,None]*ref.real.new_tensor([1.,1.,1.,1.,.25])
    if (rms(shifts)-requested).abs().amax()>5e-6 or not bool(shifts.isfinite().all()):
        raise ValueError("Unmatched envelope action energy")
    orth_parts = separate * (amplitude*good)[:,None,None]
    torch.testing.assert_close(orth_parts.sum(1),shifts[:,2],atol=3e-6,rtol=2e-5)
    own_changes = (fields[1]-pair)*good[:,None,None]
    return shifts,orth_parts,own_changes,good,p


@torch.no_grad()
def predict(y,stack,gate,parent,frame):
    route,previous,versions = parent
    operators,models,cut = frame
    raw,pair,_,_,_,take,t,h,amount,_,fixed = u.native_views(y,stack,gate)
    idx = u.choose(pair,u.regression(route,fixed))
    delta,active,dose = f.local_controls(t,h,amount,take,pair,idx,previous,versions)
    menu = f.menu_for(t,operators)
    feature = f.evidence(t,menu)
    disturbed = f.estimate(models["disturbance"],feature[:,:2].mean(1)).mean(-1)
    if not bool(disturbed.isfinite().all()):
        raise ValueError("Invalid contamination score")
    eligible = disturbed>cut
    shifts,parts,own,good,align = candidates(menu,idx,eligible)
    ref = u.at(pair,idx)
    old = ref+delta[:,0]
    d,g = (delta[:,1:3]+parts).unbind(1)
    revised = old[:,None]+shifts
    both = revised[:,MODES.index(PRIMARY)]
    torch.testing.assert_close(ref+d+g,both,atol=6e-6,rtol=2e-5)
    # Joint-vs-individual total energy is matched per window, including 2013 updates.
    levels = rms(u.window(both-ref))
    def match(edit):
        value = u.window(edit)
        norm = rms(value)
        missing = (norm<1e-8)&(levels>1e-7)
        z = torch.where((norm>=1e-8)[...,None],value*(levels/norm.clamp_min(1e-8))[...,None],0.)
        if (rms(z)-levels).abs().masked_fill(missing,0.).amax()>5e-6:
            raise ValueError("Unequal local withdrawal dose")
        return z.flatten(1),missing.any(1)
    dm,miss_d = match(d)
    gm,miss_g = match(g)
    solo = torch.stack([j.standalone(versions[j.PRIMARY],a,t,h,pair) for a in range(2)],1)
    whole = pair+own+(solo*dose[:,None,:,None]).flatten(-2)
    local = torch.stack((ref+d,ref+g,ref+dm,ref+gm,old+parts[:,0],old+parts[:,1],
                         ref+shifts[:,2],ref+shifts[:,0]),1)
    detail = torch.cat((old[:,None],revised,local,whole,pair+own),1)
    if not bool(detail.isfinite().all()):
        raise ValueError("Invalid frame model")
    return raw,pair,detail,idx,active,good,eligible,miss_d|miss_g,align


def report(panes,side):
    base,detail,idx,active,good,eligible,missing,cosine = (torch.stack(x) for x in zip(*panes,strict=True))
    d,g,timed,pawr = base.unbind(2)
    ref = torch.where(idx==0,d,timed)
    native = d if side=="wisig" else g
    frozen = detail[:,:,0]
    forms = dict(zip(MODES,detail[:,:,1:6].unbind(2),strict=True))
    main = forms[PRIMARY]
    dp,gp,dm,gm,up_d,up_g,bare,direct,solo_d,solo_g,sd,sg = detail[:,:,6:].unbind(2)
    cmp = u.repeat.paired_counts
    def record(z):
        return dict(count=int(z.sum()),native=cmp(z,native),pawr=cmp(z,pawr),frozen=cmp(z,frozen))
    scope = lambda w:torch.where(missing,main,w)
    return dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),frozen=int(frozen.sum()),
        reference=int(ref.sum()),prior_writes=int(active.sum()),eligible=int(eligible.sum()),writes=int(good.sum()),
        together=int((active&good).sum()),unmatched=int(missing.sum()),usage=torch.bincount(idx.flatten(),minlength=2).tolist(),
        positive=int((good&(cosine>0)).sum()),cosine_sum=float(cosine[good].double().sum()),
        policies={key:record(z) for key,z in forms.items()},bare=record(bare),direct=record(direct),
        standalone=[dict(**record(sd),change=cmp(sd,d)),dict(**record(sg),change=cmp(sg,timed))],
        natural=[cmp(main,gp),cmp(main,dp)],matched=[cmp(main,scope(gm)),cmp(main,scope(dm))],
        whole=[cmp(main,solo_g),cmp(main,solo_d)],upgrade=[cmp(main,up_g),cmp(main,up_d)],
        local=cmp(main,ref),old_local=cmp(main,bare),third=cmp(main,forms['no_peer']),
        orthogonal=cmp(main,forms['direct']),vs_equal=cmp(main,forms['equal']),
        interaction=int(main.sum()-bare.sum()-frozen.sum()+ref.sum()),
        exclusive=int((main&~ref&~dm&~gm&~missing).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,stack,gate,parent,frame,reader,control,batch,index):
    clean = bank["clean"][rows.tolist()]
    target = torch.cat([reader(z.cuda()).argmax(1) for z in clean.split(batch)])
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    panes = []
    for view,signals in enumerate(u.repeat.fresh_views(project,side,bank,rows,index)):
        parts = []
        for a in range(0,len(rows),batch):
            y=signals[a:a+batch].cuda()
            raw,pair,detail,idx,active,good,eligible,missing,cosine = predict(y,stack,gate,parent,frame)
            original=q.compact.forward(*control,y)
            controls=torch.cat((raw,pair[:,1:2],original[:,None]),1)
            scores=q.study.classified(reader,controls,batch,classes).argmax(2)
            selected=scores[:,(0,2)]
            predicted=u.at(selected,idx)[:,None].expand(-1,detail.shape[1]).clone()
            predicted[:,-4:]=selected.repeat(1,2)
            need=active|good
            if bool(need.any()):
                predicted[need]=q.study.classified(reader,detail[need],batch,classes).argmax(2)
            truth=target[a:a+len(y),None]
            parts.append(tuple(v.cpu() for v in (scores==truth,predicted==truth,idx,active,good,eligible,missing,cosine)))
        panes.append(j.pack(parts))
        print(TAG+"_HELD",side,index,view,len(rows),flush=True)
    return {k:report(v,side) for k,v in (("clean",panes[:1]),("suburban",panes[1:2]),
                                        ("urban",panes[2:]),("disturbed",panes[1:]))}


@torch.no_grad()
def run(project,side,out):
    start=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=s.parent_models(project,side)
    parent=f.load_parent(project,side)
    example=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    predict(example,stack,gate,parent,frame)
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    groups=u.held_groups(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    batch=48 if side=="wisig" else 24
    panels=[]
    for cohort,items in zip(("1963","1993"),groups,strict=True):
        for index,(bank,rows,origin) in enumerate(items):
            result=evaluate(project,side,bank,rows,stack,gate,parent,frame,reader,control,batch,index)
            panels.append(dict(origin=origin,cohort=cohort,results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{index}.json",panels[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,seed=SEED,primary=PRIMARY,operator_run=s.PARENT,
        local_run=f.PARENT,ratio=RATIO,dose=DOSE,hold=[450]*len(panels),panels=panels,elapsed_seconds=time.perf_counter()-start,
        claim="Same-source operators only. Exposed source U diagnostic; no new gate fit."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing complementary-envelope outputs")
    run(args.project,args.side,out)
