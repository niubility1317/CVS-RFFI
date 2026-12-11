"""Test identification-margin directions in the matched receive/donor basis space."""

import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_clean_projection as clean


stage, eq, study, prior, compact, dual = clean.stage, clean.eq, clean.study, clean.prior, clean.compact, clean.dual
GROUPS, EPSILON = 4, .001
DOSES, NAMES = clean.DOSES, clean.NAMES


def mixing(device):
    return torch.as_tensor(((1.,1.,1.,1.),(1.,-1.,1.,-1.),(1.,1.,-1.,-1.),(1.,-1.,-1.,1.)),device=device)


def probe_waves(a,pool,support,norm):
    b,w,d,n=pool.shape
    h=mixing(pool.device)
    block=h.repeat_interleave(w//GROUPS,dim=1)
    patch=(pool*norm[:,:,None,None]*support[:,:,None,None]).transpose(1,2)
    update=EPSILON*patch[:,:,None]*block[None,None,:,:,None]
    trial=torch.stack((update,-update),3).flatten(1,3).flatten(-2)
    return a[:,None]+trial,h


def derivatives(margin,h):
    b=margin.shape[0]
    f=margin.reshape(b,-1,GROUPS,2)
    centered=(f[...,0]-f[...,1])/(2*EPSILON)
    return (centered@h).transpose(1,2)/GROUPS


def gram_direction(pool,norm,level,support,gradient):
    b,w,d,n=pool.shape
    v=pool*(norm/level[:,None]*support)[:,:,None,None]
    block=v.unflatten(1,(GROUPS,-1)).transpose(2,3).flatten(-2)
    gram=(block@block.conj().transpose(-1,-2)).real/block.shape[-1]
    floor=(.06*gram.diagonal(dim1=-2,dim2=-1).mean(-1)).clamp_min(1e-7)
    ident=torch.eye(d,device=pool.device,dtype=floor.dtype)
    beta,info=torch.linalg.solve_ex(gram+floor[...,None,None]*ident,gradient[...,None])
    if bool(info.any()):
        raise ValueError("Identity sensitivity ridge did not solve")
    b_window=beta.squeeze(-1).repeat_interleave(w//GROUPS,dim=1)
    return (pool*b_window[...,None]).sum(2)


def candidates(y,a,pool,support,norm,gradient):
    req=torch.as_tensor((0,4),device=y.device)
    other=torch.as_tensor((1,2,3,5),device=y.device)
    level=eq.power(y).sqrt().clamp_min(1e-10)
    directions=torch.stack((gram_direction(pool[:,:,req],norm,level,support,gradient[:,:,req]),
        gram_direction(pool[:,:,other],norm,level,support,gradient[:,:,other]),
        gram_direction(pool,norm,level,support,gradient)),1)
    ref=a.unflatten(-1,(-1,pool.shape[-1]))
    step=eq.unit_direction(directions)*norm[:,None,:,None]
    cap=(max(DOSES)*step.abs()<=eq.AMP_CAP*ref.abs()[:,None]+1e-8).all(3).all(1)
    common=support&cap&(eq.power(directions)>1e-14).all(1)
    step=step*common[:,None,:,None]
    choices=ref[:,None,None]+step[:,:,None]*y.real.new_tensor(DOSES)[None,None,:,None,None]
    target=norm[:,None,None]*common[:,None,None]*y.real.new_tensor(DOSES)[None,None,:,None]
    error=((eq.power(choices-ref[:,None,None]).sqrt()-target).abs()/level[:,None,None,None]).amax()
    if not bool(choices.isfinite().all()) or error>1e-6:
        raise ValueError("Identity sensitivity comparison alters actual per-window dose")
    return choices.flatten(-2).flatten(1,2),common


@torch.no_grad()
def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    bank,_,old=compact.source(project,side)
    rows=stage.role_rows(bank,old)
    raw=bank["clean"][rows.tolist()]
    pseudo=torch.cat([teacher(x.cuda()) for x in raw.split(batch)]).argmax(1)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    views=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        parts=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            end,mid=paths(y)
            anchor=study.parent_index(y,end,mid,parent)
            a,pool,support,norm=clean.basis_pool(y,end,mid,anchor)
            trial,h=probe_waves(a,pool,support,norm)
            p=study.classified(teacher,trial,batch,classes)
            identities=pseudo[i:i+batch]
            diff=derivatives(stage.target_margin(p,identities),h)
            cand,valid=candidates(y,a,pool,support,norm,diff)
            z=study.classified(teacher,torch.cat((a[:,None],cand),1),batch,classes)
            hit=z.argmax(2)==identities[:,None]
            margins=stage.target_margin(z,identities)
            parts.append(tuple(x.cpu() for x in (hit,margins,anchor,valid.sum(1))))
        hit,m,anchor,n=(torch.cat(x) for x in zip(*parts,strict=True))
        use=n>0
        base=hit[:,0]
        row=dict(scene=scene,base=int(base.sum()),active=int(use.sum()),windows=int(n.sum()),by_mode={},paired={})
        row["dura_reference"]=int((use&(anchor==0)).sum())
        row["gain_reference"]=int((use&(anchor==1)).sum())
        for j,mode in enumerate(NAMES):
            records={}
            for k,dose in enumerate(DOSES):
                b=1+j*len(DOSES)+k
                yes=hit[:,b]
                g,harm=use&yes&~base,use&~yes&base
                records[str(dose)]=dict(correct=int(yes.sum()),gain=int(g.sum()),harm=int(harm.sum()),
                    mean_margin=float(((m[:,b]-m[:,0])*use).sum()/use.sum().clamp_min(1)))
            row["by_mode"][mode]=records
        for k,dose in enumerate(DOSES):
            both=hit[:,1+2*len(DOSES)+k]
            row["paired"][str(dose)]={}
            for j,mode in enumerate(NAMES[:2]):
                v=hit[:,1+j*len(DOSES)+k]
                row["paired"][str(dose)][mode]=dict(gain=int((both&~v&use).sum()),harm=int((~both&v&use).sum()))
        views.append(row)
        print("PAWR_MARGIN_DIRECTION_U",side,scene,row["active"],flush=True)
    dual.bench.write_json(out/"source-u.json",dict(side=side,rows=len(rows),groups=GROUPS,epsilon=EPSILON,
        elapsed_seconds=time.perf_counter()-start,views=views,
        claim="Source-U teacher-guided basis-space diagnostic, no V or actual TX. No inference policy."))
    print("PAWR_MARGIN_DIRECTION_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
