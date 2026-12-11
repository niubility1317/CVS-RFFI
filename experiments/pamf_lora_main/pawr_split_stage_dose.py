"""Measure the dose response of intermediate PAWR recovery-path information on source U."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pawr_split_dose_mix as mix


eq, study, prior, compact, dual = mix.eq, mix.study, mix.prior, mix.compact, mix.dual
SEED = 2026121417
COUNT = 720
DOSES = (.0015, .003, .006)
DIRECTIONS = ("received", "aligned_endpoint", "coarse", "innovation")


def role_rows(bank, held):
    rank, gate, cal = mix.partitions(bank, held)
    seen = np.sort(np.concatenate((rank, gate, cal, held)))
    raw = bank["source_group_rows"]
    groups = np.asarray(raw.tolist() if torch.is_tensor(raw) else raw)
    keys = np.unique(groups)
    rng = np.random.default_rng(SEED)
    rows = np.concatenate([rng.choice(np.setdiff1d(np.flatnonzero(groups == k), seen, assume_unique=True),
                                      COUNT//len(keys), replace=False) for k in keys])
    if len(rows) != COUNT or len(np.intersect1d(rows, seen)) or len(np.unique(rows)) != COUNT:
        raise ValueError("The source-U diagnostic requires its own physical packets")
    return rows


def directions(y, endpoints, middle, anchor):
    width = 32 if y.shape[-1] == 256 else 128
    radius = 2 if width == 32 else 0
    rows = torch.arange(len(y), device=y.device)
    a = endpoints[rows, anchor]
    mid, full = middle[rows, 1-anchor], endpoints[rows, 1-anchor]
    shape, _, _, _ = eq.local.local_alignment(endpoints, width, radius)
    g = shape[rows, anchor]
    floor = .05*eq.power(y).sqrt().clamp_min(1e-7)[:, None]
    def ratio(after, before):
        return ((after.abs()+floor)/(before.abs()+floor)).log().clamp(-.50,.50)
    stack = torch.stack((ratio(y, a), g, ratio(mid, y), ratio(full, mid)), 1)
    active = (a.abs() > floor) & (y.abs() > floor)
    frame = stack.unflatten(-1, (-1,width))
    reference = a.unflatten(-1, (-1,width))
    waveform_direction = (reference.abs()[:,None]*torch.expm1(frame))*active.unflatten(-1,(-1,width))[:,None]
    unit = eq.unit_direction(waveform_direction)
    norm = eq.power(y.unflatten(-1, (-1,width))).sqrt()
    bound = (max(DOSES)*norm[:,None,:,None]*unit.abs() <= eq.AMP_CAP*reference.abs()[:,None]+1e-9).all(3).all(1)
    support = bound & (eq.power(waveform_direction) > 1e-14).all(1) & (norm > 0)
    phasor = torch.polar(torch.ones_like(reference.real),torch.angle(reference))
    delta = unit*norm[:,None,:,None]*support[:,None,:,None]*phasor[:,None]
    return a, delta, support


def verify(y, a, candidate, support):
    width = y.shape[-1]//support.shape[-1]
    wave_delta = (candidate-a[:,None,None,None]).unflatten(-1,(-1,width))
    denom = eq.power(y).clamp_min(1e-14).sqrt()
    power = eq.power(y.unflatten(-1,(-1,width))).sqrt()/denom[:,None]
    doses = y.real.new_tensor(DOSES)
    desired = power[:,None,None,None]*support[:,None,None,None]*doses[None,None,:,None,None]
    measured = eq.power(wave_delta).sqrt()/denom[:,None,None,None,None]
    if not bool(measured.isfinite().all()) or (measured-desired).abs().amax() > 1e-6:
        raise ValueError("Direction stage comparison changes the window dose or support")


def target_margin(logits, index):
    chosen = index[:,None,None].expand(*logits.shape[:2],1)
    z = logits.gather(2, chosen).squeeze(2)
    rival = logits.scatter(2,chosen,-torch.inf).amax(2)
    return z-rival


@torch.no_grad()
def run(project, side, out, batch):
    net,parent = prior.source_parent(project,side)
    reader = dual.identity.reader(project,side)
    study.smoke(net,parent,reader,side)
    bank,_,held = compact.source(project,side)
    rows = role_rows(bank,held)
    target = torch.cat([reader(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    result = []
    for v, received in enumerate(prior.prev.source_views(project,side,bank,rows)):
        chunks = []
        for i in range(0,len(rows),batch):
            y = received[i:i+batch].cuda()
            end,mid = net(y)
            aidx = study.parent_index(y,end,mid,parent)
            a,step,support = directions(y,end,mid,aidx)
            step = step.flatten(-2)
            doses = torch.as_tensor(DOSES,device=y.device,dtype=y.real.dtype)
            delta = step[:,:,None,None]*doses[None,None,:,None,None]
            delta = torch.cat((delta,-delta),3)
            candidate = a[:,None,None,None]+delta
            verify(y,a,candidate,support)
            cand = candidate.flatten(1,3)
            waves = torch.cat((a[:,None],cand),1)
            logits = study.classified(reader,waves,batch,classes)
            ids = target[i:i+batch]
            hit = logits.argmax(2)==ids[:,None]
            margin = target_margin(logits,ids)
            chunks.append(tuple(t.cpu() for t in (hit,margin,support.any(1),aidx)))
        h,m,s,anchor = (torch.cat(v) for v in zip(*chunks,strict=True))
        base = h[:,0]
        acts = h[:,1:].reshape(-1,len(DIRECTIONS),len(DOSES),2)
        soft = m[:,1:].reshape_as(acts)-m[:,0,None,None,None]
        stage = {}
        for k,name in enumerate(DIRECTIONS):
            summary = {}
            for j,dose in enumerate(DOSES):
                a,b = acts[:,k,j].unbind(1)
                r,t = soft[:,k,j].unbind(1)
                which = r>t
                margin = torch.where(s,r-t,0.)
                record = dict(gain=int((s&a&~base).sum()),harm=int((s&~a&base).sum()),
                    rev_gain=int((s&b&~base).sum()),rev_harm=int((s&~b&base).sum()),
                    benefit_margin=float(margin.sum()/s.sum().clamp_min(1)),
                    signed_preference=int((s&which).sum()),base_correct=int(base.sum()))
                summary[f"{dose:.4f}"] = record
            signed = soft[:,k,:,0]-soft[:,k,:,1]
            summary["all_doses_positive"] = int((s & (signed > 0).all(1)).sum())
            summary["all_doses_reverse"] = int((s & (signed < 0).all(1)).sum())
            summary["gain_at_two_or_more"] = int((s & ~base & (acts[:,k,:,0].sum(1) >= 2)).sum())
            summary["harm_at_two_or_more"] = int((s & base & ((~acts[:,k,:,0]).sum(1) >= 2)).sum())
            stage[name] = summary
        result.append(dict(view=v,editable=int(s.sum()),reference_dura=int((s&(anchor==0)).sum()),
                           reference_gain=int((s&(anchor==1)).sum()),stages=stage))
        print("PAWR_STAGE_DOSE_SOURCE_U",side,v,int(s.sum()),flush=True)
    dual.bench.write_json(out/"source-u.json",dict(side=side,packets=len(rows),views=result,
        comparison="Frozen same-source pseudo-identity only, no V or true TX."))
    print("PAWR_STAGE_DOSE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
