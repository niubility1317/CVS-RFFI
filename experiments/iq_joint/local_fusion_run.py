"""Disjoint reference controls and adaptive complex waveform fusion."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import local_fusion as m
import branch_impact_run as pool
from direct_paired_run import (source_meta,allocation,cache,ids_for,pieces,items,earlier,
                               angular,drift,schedule,policy_loss,monotone)
import packet_diversity_run as fixed
import edit_risk_run as risk
from local_fusion import ARMS,Recovery,choose,first,group,N,config,BINS,rms
from branch_calibration_run import branch
from complex_wave_run import normalized_target,energy,batches
from dynamic_replay_run import blocks
from fingerprint_preserve import FrozenReadout,JOINT,SEQ,PA,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy

RUN="20261219-phase1-iq-local-fusion-wisig-lora-m128-r149"
SHARDS=8
EPOCHS=4
SEED=2026124201
DRAW=2026124111
BATCH=74
STEPS=2400
POLICY_STEPS=1200
FIELDS=("loss","wave","separation","level","identity","preserve","drift","pooled","twins","competition",
        "fix","harm","rms","channel","local","deviation","gradient")
evaluate=partial(risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    cfg=config(key)
    meta=source_meta(side)
    meta["seed"]=SEED
    return dict(**meta,stage=key,origin=first(key),shared_prediction=first(key),
                epochs=EPOCHS,steps=STEPS,updates=STEPS if key==first(key) else 0,
                policy_updates=POLICY_STEPS,batch=BATCH,packets=4800,
                score_packets=1200,calibration_packets=600,choices=N+1,paired=True,
                policy_heads=3,score_separation=True,
                rule=m.RULES[ARMS.index(key)%8],**cfg)


def assemble(side,key):
    prior=branch(side,fixed,"PDV0")
    prior.key="PDV4"
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],prior)


def readout(reader,project,side,wave):
    groups=[]
    for batch in wave.split(56 if side=="lora" else 256):
        logits,_,features,*_=reader(project(batch))
        groups.append((logits,features[:,:,[JOINT,SEQ,PA]]))
    return tuple(torch.cat(t) for t in zip(*groups,strict=True))


def exact_difference(delta,required):
    # Compare the change in the needed noise correction, not two recovered outputs.
    if len(delta)!=74:
        raise ValueError("Expected 36 noise pairs and two controls")
    def paired(v):
        return v[:36]-v[36:72]
    goal=paired(required)
    estimate=paired(delta)
    return ((energy(estimate-goal)-energy(goal))/(energy(goal)+.02)).mean()


def objective(model,key,reader,project,side,data):
    y,a,s,quiet,x=data
    cfg=config(key)
    edits,d,_,level=model.editor.edits(y,a)
    scale=rms(a)
    goal=normalized_target(side,x,a)
    stable=normalized_target(side,quiet,a)
    def relative(gap,edit):
        return (energy(gap+edit)-energy(gap))/(energy(gap)+.02)
    delta=d/scale
    wave=relative((a-goal)/scale,delta).mean()+6.*energy(delta).mean()
    spectral,local=edits.unbind(1)
    separation=.5*(relative((stable-goal)/scale,spectral/scale).mean()+
                     relative((a-stable)/scale,local/scale).mean())
    noise=F.smooth_l1_loss(level,(blocks(y-s)/(blocks(s)+1.e-6)).log1p().clamp_max(5.))
    zero=wave.new_zeros(())
    rep=twins=competition=zero
    with torch.no_grad():
        clean_z,clean_f=readout(reader,project,side,x)
        prior,prior_f=readout(reader,project,side,a)
        trust,labels=clean_z.softmax(1).max(1)
        gap=margin(prior,labels)
        good=prior.argmax(1)==labels
    z,f=readout(reader,project,side,a+d)
    now=margin(z,labels)
    identity=(trust*(F.softplus(-now)-F.softplus(-gap))).mean()
    preserve=(trust*F.relu(gap.clamp(0.,2.)-now-.015)*good).mean()
    bias=drift(z,prior,labels)
    layers={"margin":[],"sequence":[1],"pa":[2],"joint":[0],"sequence_pa":[1,2]}[cfg["layers"]]
    if layers:
        before=angular(prior_f[:,:,layers],clean_f[:,:,layers],True)
        after=angular(f[:,:,layers],clean_f[:,:,layers],True)
        rep=(trust*(after-before)/(before.clamp_min(0.)+.05)).mean()
    if cfg["paired_delta"]:
        twins=exact_difference(local/scale,(stable-a)/scale)
    if cfg["complement"]:
        with torch.no_grad():
            scores=readout(reader,project,side,torch.cat((a+spectral,a+local)))[0]
            best=margin(scores,labels.repeat(2)).view(2,-1).amax(0)
            # Reward fusion escaping a shared miss, preserve a good single-branch result.
            threshold=torch.maximum(gap,best).clamp(0.,2.)
        competition=(trust*F.softplus(2*(threshold-now))*.5).mean()
    loss=(wave+.15*separation+.06*noise+.30*identity+.32*preserve+
          .25*rep+.25*bias+.15*twins+.25*competition)
    hit=z.detach().argmax(1)==labels
    details=[loss,wave,separation,noise,identity,preserve,bias,rep,twins,competition,
             (hit&~good).float().mean(),(~hit&good).float().mean(),
             energy(delta).sqrt().mean(),energy(spectral/scale).sqrt().mean(),
             energy(local/scale).sqrt().mean(),energy((d-.5*edits.sum(1))/scale).sqrt().mean()]
    return loss,torch.stack(details).detach()


def generator_step(model,key,opt,reader,project,side,data):
    opt.zero_grad(set_to_none=True)
    loss,record=objective(model,key,reader,project,side,data)
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(model.editor.field.parameters(),1.,error_if_nonfinite=True)
    if not record.isfinite().all():
        raise FloatingPointError("Invalid generator update")
    opt.step()
    return torch.cat((record,g.reshape(1)))


@torch.no_grad()
def evaluate_options(model,reader,project,side,y,a,labels):
    waves,features=model.editor.observe(y,a)
    options=torch.cat((a[:,None],waves),1)
    z,_=readout(reader,project,side,options.flatten(0,1))
    z=z.view(len(y),N+1,-1)
    hit=z.argmax(2)==labels[:,None]
    state=2*hit[:,:1].long()+hit[:,1:].long()
    return features,state,z


@torch.no_grad()
def policy_set(model,reader,project,side,bank,block):
    if block not in (4,5):
        raise ValueError("The policy may never use the generator fitting packets")
    output=[]
    for i,shard in enumerate(bank):
        q=shard[block]
        y,a=q["raw"][0]
        n=len(q['x'])
        y=torch.cat((y.flatten(0,1),q['x']))
        a=torch.cat((a.flatten(0,1),q['a']))
        labels=readout(reader,project,side,q["x"].cuda())[0].argmax(1)
        ix=torch.cat((torch.arange(n).repeat_interleave(18).repeat(2),torch.arange(n)))
        ids=torch.cat((q["ids"][:,0].repeat(2),q["ids"][::18,0]))
        scenes=torch.cat((q["ids"][:,3].repeat(2),torch.full((n,),6)))
        if len(y)!=n*37 or not torch.equal(q["ids"][::18,0][ix],ids):
            raise ValueError("Physical order lost during policy measurement")
        current=[]
        for j in range(0,len(y),48 if side=="lora" else 192):
            sl=slice(j,j+(48 if side=="lora" else 192))
            features,state,z=evaluate_options(model,reader,project,side,y[sl].cuda(),a[sl].cuda(),
                                              labels[ix[sl].cuda()])
            current.append((features,state,z))
        x,states,logits=[torch.cat(v) for v in zip(*current,strict=True)]
        output.append((x,states,ids.cuda(),scenes.cuda(),twin_support(logits,n)))
        print("POLICY_MEASUREMENT",side,block,i,flush=True)
    result=tuple(torch.cat(t) for t in zip(*output,strict=True))
    count=1200 if block==4 else 600
    if (result[0].shape!=(count*37,688) or result[2].unique().numel()!=count or
            not result[0].isfinite().all() or torch.bincount(result[3]).tolist()!=
            [count*j for j in (4,4,8,4,4,12,1)]):
        raise ValueError("Wrong amount of utility or calibration data")
    return result


def twin_support(logits,packets):
    # Concatenated [first noise, second noise, clean], 18 channel slots per packet.
    first,second,_=logits.split((18*packets,18*packets,packets))
    other=torch.cat((second,first)).softmax(-1).mean(1)
    vote=other.gather(1,logits[:-packets].argmax(-1))
    return F.pad(vote[:,1:]-vote[:,:1],(0,0,0,packets))


def event_loss(logits,states,twin):
    direction=logits[:,:,4]
    hit=states%2
    moved=(states==1)|(states==2)
    # Preference supervision includes all disagreements, upweight cases where only fusion helps.
    exclusive=(states[:,3]==1)&(hit.sum(1)==1)
    compare=(hit[:,:,None]>hit[:,None,:]).float()
    compare=compare*(1.+2.*exclusive.float()[:,None,None])
    order=F.softplus(direction[:,None,:]-direction[:,:,None])
    rank=(compare*order).sum()/compare.sum().clamp_min(1.)
    support=F.binary_cross_entropy_with_logits(direction,.5+.5*twin,reduction="none")
    weight=twin.abs()*moved
    return .15*rank+.20*(weight*support).sum()/weight.sum().clamp_min(1.)


def subset(data,mixed):
    if mixed:
        return data
    keep=data[3]!=6
    return tuple(t[keep] for t in data)


def fit_selector(selector,data,event=False):
    x,states,_,_,twin=data
    selector.center.copy_(x.mean(0))
    selector.scale.copy_(x.std(0).clamp_min(.0001))
    optimizer=torch.optim.AdamW(selector.parameters(),lr=.0005,weight_decay=.002,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,POLICY_STEPS,eta_min=.00003)
    rng=torch.Generator(device=x.device).manual_seed(SEED+15)
    log=[]
    for epoch in range(8):
        total=x.new_zeros(())
        for j in torch.randperm(len(x),device=x.device,generator=rng).view(150,-1):
            optimizer.zero_grad(set_to_none=True)
            logits=selector(x[j])
            loss=policy_loss(logits,states[j])
            if event:
                loss=loss+event_loss(logits,states[j],twin[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(selector.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            sched.step()
            total+=loss.detach()
        log.append(float(total/150))
    if not np.isfinite(log).all() or sched.last_epoch!=POLICY_STEPS:
        raise FloatingPointError("Invalid selector fit")
    return log


@torch.no_grad()
def calibrate(selector,data,mixed,table=None):
    x,states,ids,scenes,_=subset(data,mixed)
    raw=m.expected(selector(x))
    if table is None:
        table=selector
    _,packet=ids.unique(return_inverse=True)
    n=int(packet.max())+1
    weights=x.new_tensor([.25,.25,.125,.25,.25,1./12.,1.])[scenes]
    # Each included scene has mass one per packet.
    edges=torch.arange(1,BINS,device=x.device,dtype=x.dtype)/BINS
    table.cuts.copy_(torch.quantile(raw,edges,dim=0).T)
    bins=(raw[:,:,None]>table.cuts[None]).long().sum(2)
    labels=(states==1).float()-(states==2).float()
    info=[]
    for arm in range(N):
        index=packet*BINS+bins[:,arm]
        def accum(v):
            return torch.bincount(index,weights=v,minlength=n*BINS).view(n,BINS).double()
        mass=accum(weights)
        net=accum(weights*labels[:,arm])
        if not torch.allclose(mass.sum(1),torch.full((n,),7. if mixed else 6.,dtype=torch.float64,device=x.device),atol=1.e-5):
            raise ValueError("Invalid packet mass")
        for lo,hi,value,den in monotone(net.sum(0).tolist(),mass.sum(0).tolist()):
            if den==0:
                raise ValueError("Degenerate calibration bin")
            rate=value/den
            residual=net[:,lo:hi].sum(1)-rate*mass[:,lo:hi].sum(1)
            se=float(residual.norm())*(n/(n-1))**.5/den
            table.utility[arm,lo:hi]=rate
            table.lower[arm,lo:hi]=rate-se
            info.append(dict(action=arm+1,start=lo,end=hi,rate=rate,se=se,weight=den,
                             packets=int((mass[:,lo:hi].sum(1)>0).sum())))
    return info


def smoke(side):
    key=ARMS[-8]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    # Read a no-query group of current same-side U packets and actual simulated channels.
    x,y,s,info,_=next(pool.source_batches(side,0,sampler=allocation,draw=DRAW))
    assert (info[:,0]>=b.ROLES[side][0]).all()
    x=x[:38]
    s=s[:36]
    original=y[:36]
    obs=torch.cat((original,s+rms(original-s)*torch.randn_like(s),x[-2:]))
    clean=torch.cat((x[:36],x))
    signal=torch.cat((s,s,x[-2:]))
    with torch.no_grad():
        a=model.parent(obs)
        quiet=model.parent(signal)
    step=generator_step(model,key,field_optimizer(model),reader,project,side,(obs,a,signal,quiet,clean))
    target=readout(reader,project,side,clean)[0].detach().argmax(1)
    feat,states,_=evaluate_options(model,reader,project,side,obs,a,target)
    logits=model.editor.heads[2](feat)
    loss=policy_loss(logits,states)+event_loss(logits,states,torch.zeros_like(logits[:,:,4]))
    loss.backward()
    if (step[-1]<=0 or not loss.isfinite() or any(p.grad is not None for p in model.parent.parameters())
            or not any(p.grad is not None and p.grad.norm()>0 for p in model.editor.heads[2].parameters())):
        raise ValueError("Incorrect isolated gradients")
    reader.close()
    with torch.no_grad():
        # Nonconstant parameters exercise calibration indexing without any query.
        for i,table in enumerate((model.editor.heads[0],model.editor.split,*model.editor.heads[1:])):
            table.lower[i+1].fill_(.1)
        parts=model.proposals(obs[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(obs[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
        direct,_=original_evaluate(model,group(key),obs[:12],ref,exact,side,selector=choose)
        out,_=evaluate(model,group(key),obs[:12],ref,exact,side)
        for t,u in zip(direct,out,strict=True):
            np.testing.assert_allclose(t,u,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(step[-1]),torch.cuda.max_memory_allocated()//2**20,flush=True)


def field_optimizer(model):
    return torch.optim.AdamW(model.editor.field.parameters(),lr=.0002,weight_decay=.001,fused=True)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key).eval().cuda()
    model.editor.field.train()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    selected=ids_for(side)
    bank=[cache(side,i,selected[i]) for i in range(SHARDS)]
    trainable=sum(p.numel() for p in model.editor.parameters() if p.requires_grad)
    opt=field_optimizer(model)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    gen=torch.Generator().manual_seed(SEED)
    steps=0
    history=[]
    used=[]
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            block,pair=schedule(True,epoch,j)
            q=bank[j][block]
            used.append(q['ids'])
            for slot,single in batches(gen):
                data=items(q,pair,slot,single)
                record=generator_step(model,key,opt,reader,project,side,data)
                sched.step()
                steps+=1
                total+=record
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,record[0].item(),round(time.monotonic()-start,2),flush=True)
        history.append((total/600).tolist())
    ids=torch.cat(used)
    n=4800
    scenes=torch.bincount(ids[:,3])
    if steps!=STEPS or ids[:,0].unique().numel()!=n or scenes.tolist()!=[9600,9600,19200,9600,9600,28800]:
        raise ValueError("Incorrect paired step coverage")
    model.editor.field.requires_grad_(False).eval()
    elapsed=time.monotonic()-start
    scoring=policy_set(model,reader,project,side,bank,4)
    heads=model.editor.heads.train()
    log=[fit_selector(head,subset(scoring,i==0),event=i==2) for i,head in enumerate(heads)]
    middle=time.monotonic()-start
    heads.requires_grad_(False).eval()
    calibration=policy_set(model,reader,project,side,bank,5)
    if torch.cat((ids[:,0],scoring[2].cpu(),calibration[2].cpu())).unique().numel()!=n+1800:
        raise ValueError("Overlapping physical packets")
    bins=[calibrate(heads[0],calibration,True),
          calibrate(heads[0],calibration,False,model.editor.split),
          calibrate(heads[1],calibration,False),calibrate(heads[2],calibration,False)]
    reader.close()
    guard.end_reader(ref)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    counts=dict(U=dict(packets=n,unique=172800,noise_pairs=86400,clean=4800,corrupt=172800,
                       scenes=(2*scenes).tolist()),receiver_slots=torch.bincount(ids[:,1]).tolist(),
                utility=dict(packets=1200,observations=44400,dirty=43200),
                calibration=dict(packets=600,observations=22200,dirty=21600))
    params=sum(p.numel() for p in model.parameters())
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,policy_loss=log,
               params=params,trainable=trainable,pack_params=params,seconds=seconds,peak_MiB=peak,
               field_seconds=elapsed,utility_seconds=middle-elapsed,calibration_seconds=seconds-middle,bins=bins))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Group leader only")
    if stage=="train":
        return fit(side,key)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                  evaluator=evaluate,summarize=stats,
                  held_evaluator=partial(held_group,selector=choose,anchor_name="PDV4"))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
