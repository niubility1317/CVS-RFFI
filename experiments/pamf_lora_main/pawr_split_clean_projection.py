"""Estimate source-U headroom of joint receive and donor waveform directions."""

import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_stage_dose as stage


eq, study, prior, compact, dual = stage.eq, stage.study, stage.prior, stage.compact, stage.dual
PARENT = "20261211-phase1-pawr-stage-dose-source-u-lora-wisig-s2026121417-r02"
DOSES = (.003,.006,.012)
NAMES = ("received","donor","joint")
RIDGE = .06


def fit_without_window(clean, ref):
    dot = (ref*clean.conj()).sum(-1,keepdim=True)
    clean_norm = clean.abs().square().sum(-1,keepdim=True)
    energy = clean_norm.sum(1,keepdim=True)-clean_norm
    phase = (dot.sum(1,keepdim=True)-dot)/energy.clamp_min(1e-8)
    return phase*clean


def projected(basis, target):
    complex_basis = basis.transpose(-1,-2)
    basis_h = complex_basis.conj().transpose(-1,-2)
    n = basis.shape[-2]
    gram = (basis_h@complex_basis).real / basis.shape[-1]
    eye = torch.eye(n,device=basis.device,dtype=gram.dtype)
    value = (basis_h@target[...,None]).real/basis.shape[-1]
    beta,info = torch.linalg.solve_ex(gram+RIDGE*eye,value)
    if bool(info.any()):
        raise ValueError("Ridge solution failed")
    return (complex_basis*beta.transpose(-1,-2)).sum(-1)


def basis_pool(y,end,mid,anchor):
    a, radial, support = stage.directions(y,end,mid,anchor)
    width = radial.shape[-1]
    radius = 2 if width==32 else 0
    rows = torch.arange(len(y),device=y.device)
    receive = y.unflatten(-1,(-1,width))
    ref = a.unflatten(-1,(-1,width))
    _,phase,_,_ = eq.local.local_alignment(end,width,radius)
    donor_phase = phase[rows,anchor].unflatten(-1,(-1,width))
    relation = receive*ref.conj()
    center = torch.angle(relation.sum(-1,keepdim=True))
    receive_phase = (torch.angle(relation)-center).sin()
    floor = .05*eq.power(receive).sqrt()[...,None].clamp_min(1e-7)
    active = (ref.abs()>floor)&(receive.abs()>floor)
    tangential = torch.stack((1j*ref*receive_phase*active,1j*ref*donor_phase.sin()*active),2)
    radial = radial.transpose(1,2)
    pool = torch.cat((radial,tangential),2)
    return a,eq.unit_direction(pool),support,eq.power(receive).sqrt()


def candidates(y,end,mid,anchor,clean):
    a,pool,support,norm = basis_pool(y,end,mid,anchor)
    width = pool.shape[-1]
    ref = a.unflatten(-1,(-1,width))
    raw = clean.unflatten(-1,(-1,width))
    reference = fit_without_window(raw,ref)
    target = reference-ref
    req = torch.as_tensor((0,4),device=y.device)
    other = torch.as_tensor((1,2,3,5),device=y.device)
    d = torch.stack((projected(pool[:,:,req],target),projected(pool[:,:,other],target),
                     projected(pool,target)),1)
    result=eq.unit_direction(d)*norm[:,None,:,None]
    cap = (max(DOSES)*result.abs()<=eq.AMP_CAP*ref.abs()[:,None]+1e-8).all(3).all(1)
    support=support&cap&(eq.power(d)>1e-14).all(1)
    delta=result*support[:,None,:,None]
    choices=ref[:,None,None]+delta[:,:,None]*y.real.new_tensor(DOSES)[None,None,:,None,None]
    emitted=choices-ref[:,None,None]
    expected=y.real.new_tensor(DOSES)[None,None,:,None]*norm[:,None,None]*support[:,None,None]
    ok=((eq.power(emitted).sqrt()-expected).abs()/eq.power(y).sqrt().clamp_min(1e-10)[:,None,None,None]).amax()
    if not bool(choices.isfinite().all()) or ok>1e-6:
        raise ValueError("Source-U projection altered dose or mask")
    errors=(eq.power(choices-reference[:,None,None])-eq.power(target)[:,None,None])/(norm[:,None,None].square()+1e-9)
    return a,choices.flatten(-2).flatten(1,2),support,errors


@torch.no_grad()
def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    bank,_,old=compact.source(project,side)
    rows=stage.role_rows(bank,old)
    raw=bank["clean"][rows.tolist()]
    clean_label=torch.cat([teacher(part.cuda()) for part in raw.split(batch)]).argmax(1)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    views=[]
    for v,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        chunks=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            end,mid=paths(y)
            anchor=study.parent_index(y,end,mid,parent)
            a,waves,support,error=candidates(y,end,mid,anchor,raw[i:i+batch].cuda())
            q=study.classified(teacher,torch.cat((a[:,None],waves),1),batch,classes)
            tx=clean_label[i:i+batch]
            hit=q.argmax(2)==tx[:,None]
            margin=stage.target_margin(q,tx)
            fit=(error*support[:,None,None]).sum(-1)/(support.sum(1).clamp_min(1)[:,None,None])
            chunks.append(tuple(z.cpu() for z in (hit,margin,support.sum(1),fit,anchor)))
        hit,m,s,e,a=(torch.cat(z) for z in zip(*chunks,strict=True))
        can=s>0
        parent_hit=hit[:,0]
        d={"view":v,"available":int(can.sum()),"windows":int(s.sum()),"reference":int(parent_hit.sum()),
           "anchor_dura":int((can&(a==0)).sum()),"anchor_gain":int((can&(a==1)).sum()),"modes":{}}
        for j,name in enumerate(NAMES):
            result={}
            for i,dose in enumerate(DOSES):
                ix=1+j*len(DOSES)+i
                p=hit[:,ix]
                z=m[:,ix]-m[:,0]
                result[str(dose)]=dict(correct=int(p.sum()),gain=int((p&~parent_hit&can).sum()),
                    harm=int((~p&parent_hit&can).sum()),margin=float((z*can).sum()/can.sum().clamp_min(1)),
                    normalized_rx_error_change=float((e[:,j,i]*can).sum()/can.sum().clamp_min(1)),
                    physical_help=int(((e[:,j,i]<0)&can).sum()))
            d["modes"][name]=result
        views.append(d)
        print("PAWR_PROJECTION_U",side,v,d["available"],flush=True)
    dual.bench.write_json(out/"source-u.json",dict(side=side,packets=len(rows),views=views,
        elapsed_seconds=time.perf_counter()-start,claim="Clean-informed oracle on source-U only. No classifier truth."))
    print("PAWR_PROJECTION_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
