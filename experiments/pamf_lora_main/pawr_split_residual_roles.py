"""A reference update, its independently fitted opposite-stage complement, and a phase trajectory."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_directional_dose as dd
from . import pawr_split_separated_fields as s

z,a,old,t,r,u,f,q,weak=dd.z,dd.a,dd.old,dd.t,dd.r,dd.u,dd.f,dd.q,dd.weak
rms,window,dot,norm=z.rms,z.window,z.dot,z.norm
SEED=2026122153
TAG="PAWR_RESIDUAL_ROLES"
PARENT=dd.PARENT
PHASE="20261212-phase1-pawr-separated-fields-lora-wisig-s2026122133-r01"
PHASE_COMMIT="82ca64d7f2f198ca487a19b985b2c5c32524be50"
PRIMARY="complement"
NAMES=("prior_other","wider","complement","plus_phase","no_peer","phase_reverse","negative",
       "double","matched_d","matched_g","natural_d","natural_g","natural_p","endpoint_d","endpoint_g",
       "joint_d","joint_g","opposite_only","endpoint_phase_d","endpoint_phase_g")


def load_phase(project,side):
    root=project/"runs"/PHASE
    if (root/"CODE_COMMIT").read_text().strip()!=PHASE_COMMIT:
        raise ValueError("Wrong phase-learning release")
    ck=torch.load(root/side/"fields.pt",weights_only=True,map_location="cpu")
    if (ck["side"],ck["seed"],ck["steps"],ck["parent"],ck["train"])!=(side,s.SEED,s.STEPS,z.PARENT,1800):
        raise ValueError("Wrong frozen phase path")
    net=s.Field(ck["width"][2],2,True)
    net.load_state_dict(ck["models"]["remote"][2],strict=True)
    return net.cuda().eval().requires_grad_(False)


def project(x,axis):
    direction=norm(axis)
    return x-dot(x,direction)[...,None]*direction


def peer_field(local,context):
    # Vector agreement and its magnitude are both learned independently for each branch.
    confidence=dot(norm(local),norm(context)).clamp(-1.,1.)
    average=.5*(local+context)
    gain=5.*(.5+.5*confidence.clamp_min(0.))
    level=rms(average)*gain
    return average*(gain/torch.sqrt(1.+(level/1.35).square()))[...,None]


def phase_field(states,start,axis,model):
    atoms,size,support,inputs=s.features(states,start)
    angle=model(inputs[2],support).squeeze(-1)
    move=project(atoms[:,:,3]*size[...,None]*angle[...,None],axis)
    unit=rms(axis)
    # Up to 40 percent of the reference step without promoting near-zero phase estimates.
    return move*(.4/torch.sqrt(rms(move).square()+(.4*unit).square()).clamp_min(1e-8))[...,None]


def combine(axis,b,c):
    length=axis.abs().square().mean(-1).sqrt()
    x=axis
    y=b*length[...,None]
    p=c*length[...,None]
    scale=(length/rms(x+y+p).clamp_min(1e-8))[...,None]
    return torch.stack((x*scale,y*scale,p*scale),1)


def render(axis,peer,phase,idx):
    zero=torch.zeros_like(axis)
    base,add,aux=combine(axis,peer,phase).unbind(1)
    anchor=combine(axis,peer,zero).sum(1)
    extra=combine(axis,zero,phase).sum(1)
    full=base+add+aux
    # Primary measurement has no phase component. For it, matched removal of the peer returns the anchor.
    only,sole,_=combine(axis,peer,zero).unbind(1)
    d=torch.where(idx[:,None,None]==0,only,sole)
    g=torch.where(idx[:,None,None]==1,only,sole)
    dm,md=t.n.matched(d.flatten(1),anchor.flatten(1))
    gm,mg=t.n.matched(g.flatten(1),anchor.flatten(1))
    side=torch.where(idx[:,None,None]==0,window(gm),window(dm))
    rev=combine(axis,-peer,zero).sum(1)
    # Phase remains when either learned branch is withdrawn in the three-field test.
    fd=torch.where(idx[:,None,None]==0,base,add)
    fg=torch.where(idx[:,None,None]==1,base,add)
    keep_d,ad=t.n.matched((fd+aux).flatten(1),full.flatten(1))
    keep_g,ag=t.n.matched((fg+aux).flatten(1),full.flatten(1))
    if torch.stack([(rms(x)-rms(axis)).abs().max() for x in (anchor,extra,full,rev)]).max()>6e-6:
        raise ValueError("Unequal rotation energy")
    return (anchor,full,extra,combine(axis,peer,-phase).sum(1),rev,2*anchor,window(dm),window(gm),d,g,base+add),side,keep_d,keep_g,md|mg,ad|ag


@torch.no_grad()
def predict(data,idx,frame,weights,heads,phase_net):
    states=data["t"]
    pair=data["pair"]
    starts=data["menu"][:,:,2]
    ref=u.at(pair,idx)
    start=u.at(starts,idx)
    changes=window(start-ref)
    learned=z.fields(states,ref,start-ref,frame,weights,heads)[0]
    local,context=u.at(learned,1-idx).unbind(1)
    peer=peer_field(local,context)
    p0=phase_field(states,start,changes,phase_net)
    base2=z.rotate(changes,torch.zeros_like(changes),context,2.)[0]
    base5=z.rotate(changes,torch.zeros_like(changes),context,5.)[0]
    wave,side,fd,fg,missing,missing3=render(changes,peer,p0,idx)
    internal=ref[:,None]+torch.stack((base2,base5,*wave),1).flatten(-2)
    only=[]
    for i in range(2):
        step=window(starts[:,i]-pair[:,i])
        ph=phase_field(states,starts[:,i],step,phase_net)
        only.append(pair[:,i]+combine(step,torch.zeros_like(ph),ph).sum(1).flatten(1))
    other=ref[:,None]+torch.stack((fd,fg,side.flatten(1)),1)
    output=torch.cat((internal,starts,other,torch.stack(only,1)),1)
    if output.shape[1]!=len(NAMES) or not bool(output.isfinite().all()):
        raise ValueError("Invalid complementary waveform table")
    return output,missing,missing3


def report(panes,side):
    controls,hit,idx,enable,use,missing,missing3=(torch.stack(v) for v in zip(*panes,strict=True))
    d,g,pawr,guard,prev=controls.unbind(2)
    native=d if side=="wisig" else g
    waves=dict(zip(NAMES,hit.unbind(2),strict=True))
    cmp=a.compare
    def row(v):
        return dict(count=int(v.sum()),native=cmp(v,native),pawr=cmp(v,pawr),guard=cmp(v,guard),previous=cmp(v,prev))
    primary=waves[PRIMARY]
    triple=waves["plus_phase"]
    peer=waves["opposite_only"]
    masks=~missing
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
        guard=int(guard.sum()),previous=int(prev.sum()),low=int((~enable).sum()),writes=int(use.sum()),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(),unmatched=int(missing.sum()),unmatched3=int(missing3.sum()),
        exclusive=int((primary&~guard&~peer&masks).sum()),variants={k:row(v) for k,v in waves.items()},
        natural=[cmp(primary,waves[k]) for k in ("natural_g","natural_d")],
        matched=[cmp(primary,torch.where(missing,primary,waves[k])) for k in ("matched_g","matched_d")],
        whole=[cmp(primary,waves[k]) for k in ("endpoint_g","endpoint_d")],
        supplemental=[cmp(primary,torch.where(idx!=i,guard,primary)) for i in (0,1)],
        phase_only=cmp(waves["no_peer"],guard),phase_added=cmp(triple,primary),
        matched3=[cmp(triple,torch.where(missing3,triple,waves[k])) for k in ("joint_g","joint_d")]+[cmp(triple,primary)],
        whole3=[cmp(triple,waves[k]) for k in ("endpoint_phase_g","endpoint_phase_d")]+[cmp(triple,primary)],
        phase_natural=cmp(triple,waves["natural_p"]),vs_other=cmp(primary,waves["prior_other"]))


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads,phase_net):
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panels=[]
    for view,signals in enumerate(a.draw_views(project,side,bank,rows,index)):
        if view==0:
            clean=signals
            reference=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
        chunks=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            data=r.grid(y,stack,gate,parent,frame)
            idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
            _,before,use,_,_=old.waveform(data,idx,frame,weights)
            waves,missing,missing3=predict(data,idx,frame,weights,heads,phase_net)
            base=q.compact.forward(*control,y)
            static=q.study.classified(reader,torch.cat((data["raw"],base[:,None]),1),batch,classes).argmax(2)
            enabled=data["eligible"]
            table=torch.cat((before[:,[0,2]],waves),1)
            result=torch.empty(table.shape[:2],dtype=static.dtype,device=y.device)
            if bool((~enabled).any()):
                result[~enabled]=reader(y[~enabled]).argmax(1)[:,None]
            if bool(enabled.any()):
                result[enabled]=q.study.classified(reader,table[enabled],batch,classes).argmax(2)
            target=reference[i:i+len(y),None]
            chunks.append(tuple(v.cpu() for v in (torch.cat((static,result[:,:2]),1)==target,result[:,2:]==target,
                idx,enabled,use,missing,missing3)))
        panels.append(t.n.j.pack(chunks))
        print(TAG+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*a.REPEATS:
        raise ValueError("Incomplete simulation schedule")
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(a.REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {name:report(parts,side) for name,parts in cuts.items()}


def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    with torch.no_grad():
        u.smoke(side,stack,gate)
        frame=old.p.s.parent_models(project,side)
        weights=t.locked(project,side)
        risk=z.frozen_risk(project,side)
        heads=dd.frozen(project,side)
        phase_net=load_phase(project,side)
        parent=f.load_parent(project,side)
        models=old.p.comparator(project,side)
        y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        data=r.grid(y,stack,gate,parent,frame)
        idx=old.routes(data,models,risk)[:,old.ROUTES.index(old.PRIMARY)]
        predict(data,idx,frame,weights,heads,phase_net)
        print(TAG+"_NO_QUERY_PASS",side,flush=True)
    batch=48 if side=="wisig" else 24
    groups=a.panels(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,weights,models,reader,control,batch,risk,heads,phase_net)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,phase=PHASE,train=0,seed=SEED,
        primary=PRIMARY,hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,
        elapsed_seconds=time.perf_counter()-started,
        claim="Exposed 2103 U panel. Frozen separate stage complement and optional phase; no new fit."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing complement response outputs")
    run(args.project,args.side,out)
    print(TAG+"_U_COMPLETE",args.side,flush=True)
