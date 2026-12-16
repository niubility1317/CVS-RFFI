"""Fixed source exposure: assign paired observations to restorers and protect identity."""
import sys
from functools import partial

import torch
from torch.nn import functional as F
import bindings as b
import cross_replay_run as cross
import replay_student_run as rs
import student_run as st
from fit import load, policy
from measure_run import predict_native
from panel import MIXED_READER_ARMS as ARMS
from predict import decide

RUN="20261216-phase1-iq-physical-pair-mix-wisig-lora-m36-r54"
PARENT="NA13"
ROUTES=("n5","local","random","strong","weak")
LOSSES=("base","quiet","transfer","both")


def config(row):
    if row not in ARMS:
        raise ValueError("Unknown pairing")
    j,i=divmod(int(row[2:]),5)
    return ROUTES[i],LOSSES[j]


def fraction(powers):
    return powers[:,1]/powers.sum(1).clamp_min(1.e-8)


def local_slots(powers,route,seed=st.SEED):
    if route not in ROUTES or len(powers)%2:
        raise ValueError("Invalid paired route")
    if route in ("n5","local"):
        return torch.full((len(powers),),route=="local",dtype=torch.bool)
    dose=fraction(powers).view(-1,2)
    picks=torch.randint(2,(len(dose),),generator=torch.Generator().manual_seed(seed))
    if route!="random":
        idx=dose.argmax(1)
        picks=torch.where(dose[:,0]==dose[:,1],picks,idx)
        if route=="weak":
            picks=1-picks
    return (torch.arange(2)[None,:]==picks[:,None]).flatten()


def combine(old,new,mask):
    if old.shape!=new.shape or len(mask)!=len(old):
        raise ValueError("Unequal feature streams")
    # Only one version of each view is used in training, in the original order.
    result=torch.empty_like(old)
    for start in range(0,len(old),2048):
        sl=slice(start,start+2048)
        select=mask[sl].view(-1,*([1]*(old.ndim-1)))
        torch.where(select,new[sl],old[sl],out=result[sl])
    return result


def guidance(h,clean,confidence,powers,*,mode):
    f=fraction(powers)
    distance=1-F.cosine_similarity(h,clean.detach())
    reliable=(confidence>=.95).float()
    value=0.
    if mode in ("quiet","both"):
        value=.06*(reliable*(.02/(.02+f))*distance).mean()
    if mode in ("transfer","both"):
        pair=f.reshape(-1,2)
        idx=2*torch.arange(len(pair),device=h.device)
        hard=idx+pair.argmax(1)
        easy=idx+1-pair.argmax(1)
        gap=(f[hard]-f[easy]).clamp_min(0.)
        # Require the easier observation to agree better with its own clean teacher.
        use=(distance[easy].detach()<distance[hard].detach()).float()*reliable[easy]
        d=1-F.cosine_similarity(h[hard],h[easy].detach())
        value=value+.06*(use*(gap/(gap+.05))*d).mean()
    return value


def read_source(side,src,origin,row,*,sample=False):
    route,mode=config(row)
    # XA27 has the complete fresh NA13 stream; no trained XA student is read here.
    data=cross.source(side,src,origin,"XA27")
    old=cross.mapped(b.RUNS/rs.RUN/side/"fresh.pt")
    rs.validate_stream(old,side,"fresh",rs.metadata(side,src,origin,"fresh"))
    if sample:
        width=16 if side=="lora" else 96
        for key in ("ids","restored","dose"):
            data[key]=data[key][:width]
            old[key]=old[key][:width]
    mask=local_slots(data["dose"],route)
    if route=="n5":
        data["restored"]=old["restored"]
    elif route!="local":
        data["restored"]=combine(old["restored"],data["restored"],mask)
    data["meta"].update(route=route,pair_loss=mode,local_count=int(mask.sum()),
                        original_count=int((~mask).sum()))
    return data


def run(stage,side,row=None):
    if side not in b.SIDES:
        raise ValueError(side)
    if stage=="smoke":
        row="MF18"
    route,mode=config(row)
    folder=b.RUNS/RUN/side/row
    if stage=="score" and side=="wisig":
        from score import score
        return score(folder,side,row)
    if stage not in ("train","predict","smoke"):
        raise ValueError("Independent LoRa scoring required")
    src,origin=st.joint.origin(side)
    parent=cross.parent_dir(side,PARENT)
    expected=cross.metadata(side,src,origin,PARENT,"fresh")
    if stage in ("train","smoke"):
        align=None if mode=="base" else partial(guidance,mode=mode)
        data=None
        if stage=="smoke":
            data=read_source(side,src,origin,row,sample=True)
            with torch.no_grad():
                _,exact,_=b.get_reader(side)
                test=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)[:4]])
                test=test/st.power(test).mean(1,True).sqrt()
                g=cross.restorer(parent,PARENT)
                decide(cross.reference(side,src,origin,"RS5"),exact(g(test)),side)
        frozen=(parent,cross.parameter_count(PARENT),6000+st.LONG_STEPS[side]+st.STEPS[side])
        return st.train(side,"ST3",folder,data,row=row,loader=read_source,frozen_g=frozen,
                        alignment=align)
    meta=b.read(folder/"frozen.json")
    expected.update(stage=row,route=route,pair_loss=mode,student_lr=st.hyper("ST3"),
                    g_updated=False,f_updated=True)
    if any(meta[k]!=v for k,v in expected.items()):
        raise ValueError("Incorrect frozen input assignment")
    g=cross.restorer(folder,PARENT)
    n5=load(origin/"final.pt",st.ActionN5("AF0")).cuda().eval().requires_grad_(False)
    prior=cross.reference(side,src,origin,"RS5")
    predict_native(side,row,folder,g,reader_path=folder/"reader.pt",cross=(n5,prior))


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        st.joint.N5_RUN=st.WISIG_PARENT
    run(*sys.argv[1:])
