"""Redistribute fixed packet edit energy without changing the donor direction."""

import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_donor_fusion as fusion


adoption, fixed, study, prior, compact, dual, eq = fusion.adoption, fusion.fixed, fusion.study, fusion.prior, fusion.compact, fusion.dual, fusion.eq
SEED = 2026121567
SIZES = (360, 450, 450)
RATES = fusion.RATES
DOSE = fusion.DOSE
DIRECTIONS = ("response_donor", "physical_donor")
PROFILES = ("uniform", "held_residual", "fold_consensus", "phase_coherence")


def standardize(score, supported):
    mask = supported[:, None]
    n = mask.sum(-1, keepdim=True).clamp_min(1)
    mean = (score * mask).sum(-1, keepdim=True) / n
    var = ((score-mean).square() * mask).sum(-1, keepdim=True) / n
    return ((score-mean) / var.sqrt().clamp_min(1e-5)).tanh()


def profiles(x, supported, window_energy):
    coherence = torch.linalg.vector_norm(x[..., 4:6], dim=-1).clamp(0., 1.)
    forward = standardize(x[..., 12], supported)
    phase = standardize(coherence, supported)
    trust = x[..., -1].clamp(0., 1.)
    # Bounds before normalization yield a hard maximum of 1.5x per-window dose.
    step = 1. + .20 * torch.stack((torch.zeros_like(forward), forward, forward*trust, phase), 2)
    energy = (window_energy * supported[:, None])[:, :, None]
    total = energy.sum(-1, keepdim=True)
    norm = ((step.square()*energy).sum(-1, keepdim=True) / total.clamp_min(1e-12)).sqrt().clamp_min(1e-7)
    return torch.where(supported[:, None, None], step/norm, 0.)


def redistribute(y, ref, waves, valid, feature):
    width = y.shape[-1] // valid.shape[1]
    donor = (fusion.RESPONSE, fusion.PHYSICAL)
    r = ref.unflatten(-1, (-1, width))
    delta = (waves[:, donor]-ref[:, None]).unflatten(-1, (-1, width))
    support = valid & (1.5 * delta.abs() <= eq.AMP_CAP*r[:, None].abs()+1e-8).all(-1).all(1)
    # Keep both donors genuinely active on exactly the same support.
    support = support & (eq.power(delta) > 1e-14).all(1)
    factor = profiles(feature[:, donor].float(), support, eq.power(delta))
    edit = delta[:, :, None] * factor[..., None]
    out = r[:, None, None] + edit
    expected = (eq.power(delta)*support[:,None]).sum(-1)
    realized = eq.power(out-r[:,None,None]).sum(-1)
    support_rms = eq.power(out-r[:,None,None]).sqrt()
    if not bool(out.isfinite().all()) or not torch.equal(support_rms > 0., support[:,None,None].expand_as(support_rms)):
        raise ValueError("Redistribution changed local edit support or emitted invalid IQ")
    error = ((realized-expected[...,None]).abs() / expected[...,None].clamp_min(1e-8)).amax()
    if error > 2e-4 or (factor > 1.5001).any():
        raise ValueError("Redistribution changed the packet edit-energy budget")
    distinct = (eq.power((out-out[:, :, :1]).flatten(-2)).sqrt() / eq.power(y).sqrt().clamp_min(1e-7)[:,None,None] > 1e-6)
    return out.flatten(-2).flatten(1,2), support, distinct


@torch.no_grad()
def cache(project,side,paths,parent,direction,rank,reader,bank,rows,batch,calibrate):
    old_cut = fusion.cross.previous.cutoff(project,side)
    if not calibrate:
        teacher = torch.cat([reader(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
        pawr,amp,dose,limit = compact.teacher(project,side)
    parts = []
    for scene, packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        group = []
        for i in range(0,len(packets),batch):
            y = packets[i:i+batch].cuda()
            end,ref,waves,s,_,x,score,previous,_,_ = fusion.observe(y,paths,parent,direction,rank,old_cut)
            possible,support,distinct = redistribute(y,ref,waves,s,x)
            if calibrate:
                labels = torch.empty((len(y),0),device=y.device,dtype=torch.bool)
            else:
                native = end[:,0 if side=="wisig" else 1]
                controls = torch.stack((ref,native,compact.forward(pawr,amp,dose,limit,y),previous),1)
                packed = torch.cat((controls,possible),1)
                labels = study.classified(reader,packed,batch,dual.identity.CLASSES_PER_SIDE[side]).argmax(2)==teacher[i:i+len(y),None]
            group.append(tuple(t.cpu() for t in (support.sum(1),score,labels,distinct)))
        parts.append(tuple(torch.cat(z) for z in zip(*group,strict=True)))
        print("PAWR_DONOR_PROFILE_CACHE",side,"cal" if calibrate else "held",scene,len(rows),flush=True)
    return parts


def evaluate(pane,cuts):
    windows,score,labels,distinct = pane
    ref,native,pawr,previous=labels[:,:4].T
    candidate = labels[:,4:].unflatten(1,(len(DIRECTIONS),len(PROFILES)))
    active = windows>0
    good = torch.where(active)[0]
    order = good[score[good].argsort(descending=True,stable=True)]
    anyhit = candidate.flatten(1).any(1)
    uniform = candidate[...,0].any(1)
    full = torch.ones_like(active)
    compare = fixed.robust.compare
    views = {}
    for i,rate in enumerate(RATES):
        matching = torch.zeros_like(active)
        matching[order[:round(rate*len(ref))]]=True
        rate_view = views[str(rate)]={}
        for label,edit in (("matched",matching),("calibrated",active&(score>cuts[i])),("all",active)):
            result = rate_view[label]=dict(edits=int(edit.sum()),windows=int(windows[edit].sum()),modes={})
            for d, family in enumerate(DIRECTIONS):
                result["modes"][family]={}
                for p,profile in enumerate(PROFILES):
                    final = torch.where(edit,candidate[:,d,p],ref)
                    result["modes"][family][profile]=dict(correct=int(final.sum()),vs_reference=compare(candidate[:,d,p],ref,edit),
                        vs_native=compare(final,native,full),vs_pawr=compare(final,pawr,full),vs_previous=compare(final,previous,full),
                        vs_uniform=compare(candidate[:,d,p],candidate[:,d,0],edit),distinct=int((edit&distinct[:,d,p]).sum()))
    return dict(rows=len(ref),available=len(good),native=int(native.sum()),pawr=int(pawr.sum()),previous=int(previous.sum()),
        oracle_uniform=int((active&~ref&uniform).sum()),oracle_profiles=int((active&~ref&anyhit).sum()),rates=views)


def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    direction,rank=fixed.robust.frozen_raw(project,side),adoption.load_rank(project,side)
    bank,(cal,*hold)=adoption.source(project,side,sizes=SIZES,seed=SEED,exclude_adoption=True,
                    exclude_partitions=((fusion.cross.SIZES,fusion.cross.SEED),(fusion.SIZES,fusion.SEED)))
    panels=cache(project,side,paths,parent,direction,rank,teacher,bank,cal,batch,True)
    scores=torch.cat([p[1][p[0]>0] for p in panels[1:]])
    if not len(scores):
        raise ValueError("No legal calibration support for donor dose profiling")
    cuts=torch.quantile(scores,torch.tensor([1-r for r in RATES]))
    result=[[evaluate(v,cuts) for v in cache(project,side,paths,parent,direction,rank,teacher,bank,rows,batch,False)] for rows in hold]
    dual.bench.write_json(out/"source-u.json",dict(side=side,calibration=len(cal),hold=[len(z) for z in hold],rate_cuts=cuts.tolist(),
        panels=result,elapsed_seconds=time.perf_counter()-start,dose=DOSE,claim="Frozen wave direction, common support and packet edit energy; fresh legal source U only."))
    print("PAWR_DONOR_PROFILE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
