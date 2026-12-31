"""Six independent source replay visits. Only additive fold-specific moments leave a visit."""
import time
import numpy as np
import torch
from torch.nn import functional as F

from common import BATCHES,CYCLE,PREVIOUS,RUN,SIDE,SEEDS,check,read,reader_api,save,source
from carrier import reference_rotation
from choice_fit import MICRO,dump,peak
from consensus import real_gain
from dose import (ARMS,DIM,FITS,ROOT,SEED,Portfolio,check_coef,dictionary,embed,features,
                  load,outputs,read_fold)
from inherited import PARENTS,foundation,rms
from periodic import stages
from refit import exposures
from stacked import FOLDS
from train import batches,checked,guidance,stream

COUNT=BATCHES[SIDE]
PENALTY=2.e-4
BLOCK=40 if SIDE=="wisig" else 10


def projection(target,start,end):
    v=end-start
    norm=v.abs().square().sum(1)
    prod=((target-start)*v.conj()).real.sum(1)
    return (prod/norm.clamp_min(1.e-7)).clamp(0.,1.5)


def normalize(h):
    return F.normalize(h.flatten(1),dim=1)


def targets(guide,z,delta,gold,prob,clean_h,old_p,old_h):
    # All target information belongs to this physical source packet, never a different fold.
    ramp=reference_rotation(z,gold)
    phase=(gold*(z*ramp).conj()).mean(1,True).angle()
    align=ramp*torch.polar(torch.ones_like(phase),phase)
    wave=z/rms(z)*align
    moved=z+delta
    real=z+real_gain(z,delta)
    iq=projection(gold,wave,moved/rms(moved)*align)
    phase_safe=projection(gold,wave,real/rms(real)*align)
    scores,h=guide(moved)
    h=normalize(h)
    feat=projection(clean_h,old_h,h)
    post=projection(prob,old_p,(scores/2).softmax(1))
    # Siblings are the three independent/shared replays of one packet. No validation statistics.
    joint=(iq+2*feat+post)/4
    lower=joint.reshape(-1,4)[:,1:].median(1).values.repeat_interleave(4)
    robust=.5*(joint+lower)
    benefit=((clean_h-old_h).square()-(clean_h-h).square()).sum(1)
    guard=torch.where(benefit>0,torch.minimum(feat,joint),torch.zeros_like(iq))
    return torch.stack((iq,feat,post,robust,guard,phase_safe),1)


def indices(rx,key):
    if key=="FULL":
        return torch.arange(len(rx))
    return torch.where(rx!=FOLDS.index(key))[0]


def allocate(device):
    return torch.zeros((len(FITS),DIM,DIM+len(ARMS)),device=device,dtype=torch.float64)


@torch.no_grad()
def update(port,guide,cpu,moments):
    start=time.perf_counter()
    device=moments.device
    y,x,inv,tx=[t.to(device,non_blocking=True) for t in cpu[:4]]
    rx=cpu[4]
    y=torch.cat((x[:,None],y[inv].reshape(len(x),3,-1)),1)
    if device.type=="cuda":
        torch.cuda.synchronize()
    copy=time.perf_counter()
    for i in range(0,len(x),BLOCK):
        sl=slice(i,i+BLOCK)
        parts=stages(port.api,port.base,y[sl].flatten(0,1))
        z=parts[-1]
        logits,h=guide(x[sl])
        label=tx[sl]
        known=F.one_hot(label.clamp_min(0),logits.size(1)).to(logits.dtype)
        prob=torch.where(label[:,None]>=0,known,(logits/2).softmax(1))
        before,prior=guide(z)
        clean=(x[sl]/rms(x[sl]),prob,normalize(h))
        baseline=((before/2).softmax(1),normalize(prior))
        for j,key in enumerate(FITS):
            keep=indices(rx[sl],key)
            if not len(keep):
                continue
            rows=keep.to(device)
            pos=(rows[:,None]*4+torch.arange(4,device=device)).flatten()
            panel=tuple(u[pos] for u in parts)
            delta,quality=port.fields[key](panel)
            design=embed(features(panel,delta,quality),port.bank)
            target=targets(guide,panel[-1],delta,*(t[rows].repeat_interleave(4,0) for t in clean),
                           *(t[pos] for t in baseline))
            full=torch.cat((design,target),1).double()
            moments[j].addmm_(full[:,:DIM].T,full)
    if device.type=="cuda":
        torch.cuda.synchronize()
    return copy-start,time.perf_counter()-copy


def solve(moments):
    gram,rhs=moments[:,:,:DIM],moments[:,:,DIM:]
    n=gram[:,0,0]
    check((n>0).all() and torch.isfinite(moments).all(),"bad fold moments")
    penalty=torch.eye(DIM,dtype=gram.dtype,device=gram.device)
    penalty[0,0]=0
    system=gram+PENALTY*n[:,None,None]*penalty
    beta=torch.cholesky_solve(rhs.contiguous(),torch.linalg.cholesky(system))
    check((system@beta-rhs).abs().amax()<=1.e-8*(1+rhs.abs().amax()),"incorrect ridge solve")
    beta=beta.float()
    check(torch.isfinite(beta).all(),"invalid fitted dosage")
    return {k:{a:beta[i,:,j].contiguous() for j,a in enumerate(ARMS)} for i,k in enumerate(FITS)}


def setup():
    api=reader_api(SIDE)
    guide,_=guidance(api,SIDE)
    return Portfolio(api,foundation(SIDE,"cuda"),{k:read_fold(k) for k in FITS},{},dictionary("cuda")),guide


@torch.no_grad()
def smoke():
    from choice_eval import shared_batch
    cpu=checked(SIDE,*next(batches(SIDE,"ALL",0)))
    port,guide=setup()
    moments=allocate("cuda")
    update(port,guide,cpu,moments)
    coef=solve(moments.cpu())
    port.coef={k:{a:v.cuda() for a,v in row.items()} for k,row in coef.items()}
    check([int(v) for v in moments[:,0,0]]==[4*len(indices(cpu[4],k)) for k in FITS],"incorrect fold count")
    readers=list(port.api.paper.readers(SIDE))
    check(tuple(m[0] for m in readers)==SEEDS,"readout order")
    example=torch.cat((cpu[0],cpu[0]))[:MICRO].cuda()
    pred,_=shared_batch(port.api,readers,port,outputs(),example)
    check(pred.shape==(len(example),7,3),"incorrect readout shape")
    panel=port(example[:1])[0]
    for i,a in enumerate(ARMS,5):
        check(torch.allclose(port.single(a,example[:1]),panel[:,i],atol=.0001,rtol=.0001),"deployment mismatch")
    save(ROOT/"smoke.json",dict(run=RUN,side=SIDE,query_reads=0,peak_mib=peak(),inference_peak_mib=peak()))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def cache(visit):
    folder=ROOT/f"v{visit}"
    folder.mkdir()
    batches(SIDE,"ALL",visit)
    port,guide=setup()
    moments=allocate("cuda")
    stats=np.zeros(4)
    records=torch.zeros(5,dtype=torch.long)
    labeled=torch.zeros_like(records)
    start=time.perf_counter()
    for j,cpu,decode,wait in stream(SIDE,"ALL",visit,0):
        records+=cpu[4].bincount(minlength=5)
        labeled+=cpu[4][cpu[3]>=0].bincount(minlength=5)
        stats+=[decode,wait,*update(port,guide,cpu,moments)]
        if j in (0,9) or (j+1)%100==0 or j+1==COUNT:
            print("CACHE",visit,j+1,COUNT,round(time.perf_counter()-start,2),peak(),flush=True)
    check(j+1==COUNT and int(labeled.sum())==COUNT*4 and torch.isfinite(moments).all(),"incomplete visit")
    dump(folder/"moments.pt",moments.cpu())
    save(folder/"complete.json",dict(side=SIDE,cycle=CYCLE,visit=visit,step=COUNT,run=RUN,
         seconds=time.perf_counter()-start,peak_mib=peak(),decode_wait_h2d_train_s=stats.tolist(),
         records=records.tolist(),labeled=labeled.tolist(),query_reads=0,u_tx_reads=0))


def fit():
    from choice_validate import validate
    start=time.perf_counter()
    info=[]
    moments=allocate("cpu")
    for visit in range(6):
        folder=ROOT/f"v{visit}"
        cfg=read(folder/"complete.json")
        check((cfg["run"],cfg["side"],cfg["cycle"],cfg["visit"],cfg["step"])==(RUN,SIDE,CYCLE,visit,COUNT)
              and cfg["query_reads"]==cfg["u_tx_reads"]==0,"wrong visit")
        info.append(cfg)
        moments+=torch.load(folder/"moments.pt",map_location="cpu",weights_only=True)
    counts={k:exposures(k) for k in FITS}
    records=np.sum([c["records"] for c in info],axis=0)
    labeled=np.sum([c["labeled"] for c in info],axis=0)
    check(records.tolist()==counts["FULL"] and int(labeled.sum())==COUNT*24,"record counts")
    check(moments[:,0,0].tolist()==[4*sum(counts[k]) for k in FITS],"excluded receiver in dosage fit")
    solved=solve(moments)
    fit_s=time.perf_counter()-start
    api=reader_api(SIDE)
    params=sum(p.numel() for p in read_fold("FULL").parameters())+559019+DIM
    stats=np.sum([c["decode_wait_h2d_train_s"] for c in info],axis=0)
    for a in ARMS:
        dest=ROOT/a
        dest.mkdir()
        cfg=dict(run=RUN,side=SIDE,cycle=CYCLE,arm=a,previous=PREVIOUS,seed=SEED,start_step=0,
                 total_steps=6*COUNT,bank=str(source(SIDE,"ALL")),trainable=DIM*len(FITS),deployed_trainable=DIM,
                 parent=str(PARENTS[SIDE]/"final.pt"),reader=SEEDS[0 if SIDE=="wisig" else 1],uses_reader=False,
                 penalty=PENALTY,u_tx_reads=0,query_reads=0,precision="FP32 + FP64 moments")
        state=dict(cfg,step=6*COUNT,dictionary=dictionary("cpu"),coef={k:solved[k][a] for k in FITS},counts=counts)
        check_coef(state,a)
        dump(dest/"teacher.pt",state)
        save(dest/"config.json",cfg)
        save(dest/"frozen.json",dict(step=6*COUNT,cycle=CYCLE,query_reads=0,params=params,source=cfg,
             fit_s=fit_s,shared=True,seconds=fit_s+sum(c["seconds"] for c in info),
             peak_mib=max(peak(),*(c["peak_mib"] for c in info)),observations=int(records.sum())*3,
             decode_wait_h2d_train_s=stats.tolist(),counts=counts,labeled_counts=labeled.tolist()))
    port=load(api,source=True)
    _,port.exact=guidance(api,SIDE)
    validate(port,outputs(),excluded=True)
    validate(port,outputs())
