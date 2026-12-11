"""Test exclusive time-window contributions of both branches at the same edit dose."""

import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_ratio_fusion as ratio


cg,eq,study,prior,compact,dual=ratio.cg,ratio.eq,ratio.study,ratio.prior,ratio.compact,ratio.dual
SEED=2026121643
BASE=("early_dura","late_dura","alternate_dura","alternate_gain","relative_receive","opposite_receive")
NAMES=tuple(f"{recipe}_{layout}" for recipe in ratio.FAMILIES for layout in BASE)
N=len(BASE)


def allocation(valid, merit):
    windows=valid.shape[-1]
    offset=torch.arange(windows,device=valid.device)
    first=(offset<windows//2)[None].expand_as(valid)
    even=((offset//(windows//4))%2==0)[None].expand_as(valid)
    ranked=merit.masked_fill(~valid,-torch.inf).argsort(descending=True,stable=True).argsort(1)
    benefit=(ranked < valid.sum(1,keepdim=True)//2)&valid
    return torch.stack((first,~first,even,~even,benefit,~benefit),1)


@torch.no_grad()
def alternatives(y,paths,parent,rank,direction,members,old_cut):
    end,mid=paths(y)
    _,ref,menu,legacy,previous,f,available,score=ratio.observe(
        y,lambda _: (end,mid),parent,rank,direction,members,old_cut)
    width=y.shape[-1]//available.shape[-1]
    step=(menu-ref[:,None]).unflatten(-1,(-1,width))
    patches,masks=[],[]
    for single_gain,single_dura in ((1,5),(8,12)):
        merit=(f[:,single_dura,:,12]-f[:,single_gain,:,12]).float()
        layout=allocation(available,merit)
        candidate=torch.where(layout[...,None],step[:,single_dura:single_dura+1],step[:,single_gain:single_gain+1])
        patches.append(candidate)
        masks.append(layout)
    both=torch.cat(masks,1)
    any_dura=(both&available[:,None]).any(-1)
    any_gain=(~both&available[:,None]).any(-1)
    common=available&(any_dura&any_gain).all(1)[:,None]
    output=ref[:,None]+(torch.cat(patches,1)*common[:,None,:,None]).flatten(-2)
    mask=common.repeat_interleave(width,dim=1)
    global_menu=torch.where(mask[:,None],menu,ref[:,None])
    legacy=torch.where(mask[:,None],legacy,ref[:,None])
    gain_expected=ratio.DOSE*eq.power(y.unflatten(-1,(-1,width))).sqrt()*common
    actual=eq.power((output-ref[:,None]).unflatten(-1,(-1,width))).sqrt()
    check=(actual-gain_expected[:,None]).abs()/eq.power(y).sqrt().clamp_min(1e-7)[:,None,None]
    if check.amax()>1e-6 or not bool(output.isfinite().all()):
        raise ValueError("Split windows changed the per-window edit dose")
    counts=torch.stack(((both&common[:,None]).sum(-1),(~both&common[:,None]).sum(-1)),2)
    return end,ref,previous,global_menu,legacy,output,common,score,counts,available


@torch.no_grad()
def evaluate(project,side,paths,parent,rank,direction,members,reader,bank,rows,batch):
    teacher=torch.cat([reader(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    pa,amp,dose,limit=compact.teacher(project,side)
    old_cut=cg.cross.previous.cutoff(project,side)
    panels=[]
    for view,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        parts=[]
        for i in range(0,len(packets),batch):
            y=packets[i:i+batch].cuda()
            end,ref,previous,global_menu,legacy,local,support,score,counts,previous_support=alternatives(
                y,paths,parent,rank,direction,members,old_cut)
            baseline=torch.stack((ref,end[:,0 if side=="wisig" else 1],compact.forward(pa,amp,dose,limit,y),previous),1)
            waves=torch.cat((baseline,global_menu,local,legacy),1)
            logits=study.classified(reader,waves,batch,dual.identity.CLASSES_PER_SIDE[side])
            correct=logits.argmax(-1)==teacher[i:i+len(y),None]
            parts.append(tuple(t.cpu() for t in (correct,support.sum(1),score,counts,previous_support.sum(1))))
        panes=tuple(torch.cat(col) for col in zip(*parts,strict=True))
        panels.append(summarize(*panes))
        print("PAWR_WINDOW_ALLOCATION_EVAL",side,view,len(rows),flush=True)
    return panels


def summarize(hit,windows,score,counts,old_count):
    ref,native,pawr,previous=hit[:,:4].T
    global_end=4+len(ratio.NAMES)
    g=hit[:,4:global_end]
    local=hit[:,global_end:global_end+len(NAMES)]
    old=hit[:,global_end+len(NAMES):]
    supported=windows>0
    possible=supported&~ref
    baseline=old.any(1)|g.any(1)
    joint_only=possible&~baseline&local.any(1)
    available=torch.where(supported)[0]
    order=available[score[available].argsort(descending=True,stable=True)]
    everyone=torch.ones_like(ref)
    compare=ratio.residual.fixed.robust.compare
    results={}
    for rate in ratio.RATES:
        matched=torch.zeros_like(ref)
        matched[order[:round(rate*len(ref))]]=True
        for mode,write in (("matched",matched),("all",supported)):
            out=results.setdefault(str(rate),{})[mode]=dict(writes=int(write.sum()),modes={})
            for j,name in enumerate(NAMES):
                a=local[:,j]
                full=torch.where(write,a,ref)
                d,e,h=(5,1,3) if j<N else (12,8,10)
                res=out["modes"][name]=dict(correct=int(full.sum()),vs_native=compare(full,native,everyone),
                    vs_pawr=compare(full,pawr,everyone),vs_prev=compare(full,previous,everyone),
                    vs_ref=compare(a,ref,write),vs_dura=compare(a,g[:,d],write),vs_gain=compare(a,g[:,e],write),
                    vs_half=compare(a,g[:,h],write),branch_windows=counts[write,j].sum(0).tolist(),
                    exclusive_rescues=int((joint_only&write&a).sum()))
    return dict(rows=len(ref),native=int(native.sum()),pawr=int(pawr.sum()),previous=int(previous.sum()),
        reference=int(ref.sum()),original_support=int((old_count>0).sum()),split_support=int(supported.sum()),
        old_oracle=int((possible&old.any(1)).sum()),global_oracle=int((possible&baseline).sum()),
        spatial_oracle=int((possible&(baseline|local.any(1))).sum()),spatial_exclusive=int(joint_only.sum()),rates=results)


def source(project,side):
    if side=="lora":
        bank,(*_,p0,p1)=ratio.residual.source_roles(project,side,reuse_source_fit=True)
        return bank,(p0,p1)
    op=ratio.residual.symmetric.opportunity
    sym=ratio.residual.symmetric
    rr=ratio.residual
    prior_roles=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),(cg.profile.SIZES,cg.profile.SEED),
                 (cg.SIZES,cg.SEED),(op.SIZES,op.SEED),(sym.SIZES,sym.SEED),(rr.SIZES,rr.SEED),((450,450),ratio.SEED))
    return ratio.adoption.source(project,side,sizes=(450,450),seed=SEED,exclude_adoption=True,exclude_partitions=prior_roles)


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    recognize=dual.identity.reader(project,side)
    study.smoke(paths,parent,recognize,side)
    members=ratio.load_paths(project,side)
    rank,direction=ratio.adoption.load_rank(project,side),ratio.residual.fixed.robust.frozen_raw(project,side)
    y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
    z=alternatives(y,paths,parent,rank,direction,members,cg.cross.previous.cutoff(project,side))
    if z[5].shape!=(len(y),len(NAMES),y.shape[-1]):
        raise ValueError("Spatial candidate IQ does not cover the whole received packet")
    print("PAWR_WINDOW_ALLOCATION_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,panels=source(project,side)
    result=[evaluate(project,side,paths,parent,rank,direction,members,recognize,bank,h,batch) for h in panels]
    dual.bench.write_json(out/"source-u.json",dict(side=side,held=[len(h) for h in panels],names=NAMES,panels=result,
        fresh_hold=side=="wisig",dose=ratio.DOSE,elapsed_seconds=time.perf_counter()-start,
        claim="Window allocation counterfactual only. Same sides, support/writes/dose, no fit. LoRa on already exposed U."))
    print("PAWR_WINDOW_ALLOCATION_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
