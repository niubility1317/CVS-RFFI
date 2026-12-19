"""Frozen reference peak interventions and rank-eight simulator supervision."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin as m
import branch_impact_run as pool
from direct_paired_run import (source_meta,allocation,cache,ids_for,pieces,items,earlier,
                               drift)
import packet_diversity_run as fixed
import edit_risk_run as risk
from peak_margin import ARMS,Recovery,choose,first,group,N,config,rms
from branch_calibration_run import branch
from complex_wave_run import normalized_target,energy,batches
from dynamic_replay_run import blocks
from fingerprint_preserve import FrozenReadout,RESPONSE,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy

RUN="20261219-phase1-iq-peak-margin-wisig-lora-m128-r150"
SHARDS=8
SEED=2026124301
DRAW=2026124111
BATCH=74
STEPS=2400
ADAPT=600
FIELDS=("loss","wave","separation","level","identity","preserve","drift","pairs","peak",
        "competition","trust","change","helpful","harmful","fix","harm","rms","channel","local","gradient")
evaluate=partial(risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    cfg=config(key)
    meta=source_meta(side)
    meta["seed"]=SEED
    steps=STEPS if cfg["replay"]=="off" else STEPS+600
    return dict(**meta,stage=key,origin=first(key),shared_prediction=first(key),
                steps=steps,epochs=steps//600,updates=steps if key==first(key) else 0,
                batch=BATCH,packets=4800,adapter_packets=1200,adapter_steps=ADAPT,
                adapter_count=2,paired=True,choices=N,rule=m.RULES[ARMS.index(key)%N],**cfg)


def assemble(side,key):
    prior=branch(side,fixed,"PDV0")
    prior.key="PDV4"
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],prior)


def spectrum(side,response,data):
    # Match the actual frozen PAMF response, including the native per-segment peak rule.
    if side=="lora":
        iq=data.flatten(0,1)
        z=torch.complex(iq[:,0],iq[:,1])
        mag=torch.fft.fft(z*response.chirp.to(z.dtype).conj(),n=response.fft_size).abs()
        return mag.reshape(len(data),6,-1)
    z=torch.complex(data[:,0],data[:,1])
    lo,hi=response.window
    w=z[:,lo:hi]
    cross=(w[:,20:]*w[:,:-20].conj()).sum(-1)
    omega=torch.atan2(cross.imag,cross.real+response.epsilon**2)/20
    n=torch.arange(80,device=data.device,dtype=data.dtype)
    fixed=w*torch.complex(torch.cos(-omega[:,None]*n),torch.sin(-omega[:,None]*n))
    mean=fixed.reshape(-1,4,20).mean(1)
    unit=mean/torch.sqrt(mean.abs().square().mean(-1)+response.epsilon**2)[:,None]
    bank=torch.complex(response.bank_real.to(data.dtype),response.bank_imag.to(data.dtype))
    return (unit@bank.conj().T/20).abs().square()[:,None]


def readout(reader,project,side,wave,peaks=False):
    groups=[]
    for batch in wave.split(56 if side=="lora" else 256):
        data=project(batch)
        z,h,f,*_=reader(data)
        spec=spectrum(side,reader.r.response,data) if peaks else z[:,:0]
        groups.append((z,h,f[:,:,RESPONSE],spec))
    return tuple(torch.cat(t) for t in zip(*groups,strict=True))


def pair_cost(z,prior,labels):
    # Average signed changes for each (pseudo class, its closest baseline rival).
    second=prior.masked_fill(F.one_hot(labels,z.size(1)).bool(),-torch.inf).argmax(1)
    def gap(t):
        return (t.gather(1,labels[:,None])-t.gather(1,second[:,None])).flatten()
    k=z.size(1)
    matrix=F.one_hot(labels*k+second,k*k).to(z.dtype)
    count=matrix.sum(0)
    avg=matrix.T@(gap(z)-gap(prior))/count.clamp_min(1.)
    return (avg.square()*count/(count+2.)).sum()/(count>0).sum().clamp_min(1)


def signed_peak_loss(scores,before,impact,mode,trust):
    old=before.argmax(-1)
    winner=scores.detach().argmax(-1)
    moved=winner!=old
    other=scores.detach().scatter(-1,old[...,None],-torch.inf).argmax(-1)
    def at(i):
        return scores.gather(-1,i[...,None]).squeeze(-1)
    # A smooth margin supplies a gradient through the two competing peaks.
    gap=(at(other)-at(old))/before.amax(-1).clamp_min(1.e-6)
    sign=impact.detach().tanh()*moved
    if mode=="protect":
        cost=F.softplus(gap/.01)
    elif mode=="signed":
        cost=sign.abs()*F.softplus(-sign.sign()*gap/.01)
    else:
        raise ValueError("Missing peak intervention")
    return (cost*trust[:,None]).mean(),moved.float().mean(),(sign>0).float().mean(),(sign<0).float().mean()


def anchor_terms(reader,project,side,data,cfg):
    y,a,s,quiet,x=data
    with torch.no_grad():
        clean=readout(reader,project,side,x)[0]
        trust,labels=clean.softmax(1).max(1)
        prior,_,response,spec=readout(reader,project,side,a,cfg["peak"]!="off")
        if cfg["reliable"]:
            # P(s) is the frozen recovery of this exact channel before additive noise.
            stable=readout(reader,project,side,quiet)[0]
            prob=stable.softmax(1).gather(1,labels[:,None]).squeeze(1)
            trust=trust*(.25+.75*prob)
        return prior,labels,trust,response,spec


def guidance(reader,project,side,a,change,terms,cfg):
    prior,labels,trust,old_response,before=terms
    gap=margin(prior,labels)
    z,joint,current,scores=readout(reader,project,side,a+change,cfg["peak"]!="off")
    now=margin(z,labels)
    good=prior.argmax(1)==labels
    identity=(trust*(F.softplus(-now)-F.softplus(-gap))).mean()
    preserve=(trust*F.relu(gap.clamp(0.,2.)-now-.015)*good).mean()
    bias=drift(z,prior,labels)
    zero=now.new_zeros(())
    pairs=pair_cost(z,prior,labels) if cfg["pair_cost"] else zero
    peak=moved=helped=hurt=zero
    if cfg["peak"]!="off":
        with torch.no_grad():
            # Replace one full response contribution at a time, never update PAMF.
            count=current.shape[1]
            reset=joint[:,None]+(old_response-current)/count
            without=reader.r.classify_features(reset.flatten(0,1))
            impact=now[:,None]-margin(without,labels.repeat_interleave(count)).view(-1,count)
        peak,moved,helped,hurt=signed_peak_loss(scores,before,impact,cfg["peak"],trust)
    combined=.30*identity+.32*preserve+.25*bias+.09*pairs+.012*peak
    hit=z.detach().argmax(1)==labels
    diag=(identity,preserve,bias,pairs,peak,trust.mean(),moved,helped,hurt,
          (hit&~good).float().mean(),(~hit&good).float().mean())
    return combined,now,diag


def objective(model,key,reader,project,side,data):
    y,a,s,quiet,x=data
    cfg=config(key)
    edits,_,level=model.editor.edits(y,a)
    d=.5*edits.sum(1)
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
    terms=anchor_terms(reader,project,side,data,cfg)
    identity,now,diag=guidance(reader,project,side,a,d,terms,cfg)
    protect=wave.new_zeros(())
    if cfg["complement"]:
        prior,labels,trust=terms[:3]
        with torch.no_grad():
            single=readout(reader,project,side,torch.cat((a+spectral,a+local)))[0]
            best=margin(single,labels.repeat(2)).view(2,-1).amax(0)
            threshold=torch.maximum(margin(prior,labels),best).clamp(0.,2.)
        protect=(trust*F.softplus(2*(threshold-now))*.5).mean()
    loss=wave+.15*separation+.06*noise+identity+.25*protect
    details=[loss,wave,separation,noise,*diag[:5],protect,*diag[5:],
             energy(delta).sqrt().mean(),energy(spectral/scale).sqrt().mean(),
             energy(local/scale).sqrt().mean()]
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


def calibration_targets(data,side,edits):
    # All numbers come from the same clean packet and its realized simulator trajectory.
    y,a,s,quiet,x=data
    goal=normalized_target(side,x,a)
    stable=normalized_target(side,quiet,a)
    scale=rms(a)
    sn=blocks(s).clamp_min(1.e-6)
    residual=y-s
    l,r=(edits/scale[:,None]).unbind(1)
    channel=(goal-stable)/scale
    noise=(stable-a)/scale
    def coherence(u,v):
        p=m.tiles(u*v.conj()).mean(-1)
        return p/(blocks(u)*blocks(v)+1.e-9).sqrt()
    cross=coherence(residual,s)
    detail=coherence(noise,r)
    return torch.stack(((blocks(residual)/sn).log1p().clamp_max(5.),
                        (blocks(channel)*10).log1p(),(blocks(noise)*10).log1p(),
                        cross.real,cross.imag,coherence(channel,l).real,detail.real,detail.imag),-1)


def adapt_step(model,optimizers,reader,project,side,data):
    y,a,s,quiet,x=data
    with torch.no_grad():
        edits,ctx,level=model.editor.edits(y,a)
        features=m.statistics(y,a,edits,ctx,level)
        targets=calibration_targets(data,side,edits)
        cfg=config(model.key)
        terms=anchor_terms(reader,project,side,data,cfg)
        scale=rms(a)
        error=(a-normalized_target(side,x,a))/scale
        initial=energy(error)
    out=[]
    for i,(head,opt) in enumerate(zip(model.editor.gains,optimizers,strict=True)):
        opt.zero_grad(set_to_none=True)
        d,code,weights=head(features,a,edits)
        guide,_,_=guidance(reader,project,side,a,d,terms,cfg)
        wave=((energy(error+d/scale)-initial)/(initial+.02)).mean()+6.*energy(d/scale).mean()
        aux=F.smooth_l1_loss(code,targets)
        loss=wave+guide+(.07*aux if i else 0.)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        out.extend((loss.detach(),aux.detach(),grad.detach(),weights[:,0].mean().detach(),
                    weights[:,1].mean().detach(),weights.std(2).mean().detach()))
    return torch.stack(out)


def replay_slots(ids,gen,hard):
    # For each packet keep one slot per easier scene, all ten hard slots,
    # and a second independent pair for two channels of each hard scene.
    view=ids[:,3].view(150,18)
    if not hard:
        return torch.arange(2700),torch.ones(2700,dtype=torch.long)
    base=18*torch.arange(150)[:,None]
    original=[]
    extra=[]
    for s,num in enumerate((2,2,4,2,2,6)):
        rank=torch.rand(150,18,generator=gen).masked_fill(view!=s,2.).argsort(1)
        slots=base+rank[:,:num]
        if not (ids[slots,3]==s).all():
            raise ValueError("Bad replay channel counts")
        if s in (2,5):
            original.append(slots)
            extra.append(slots[:,:2])
        else:
            original.append(slots[:,:1])
    all_slots=torch.cat(original+extra,1).flatten()
    draw=torch.ones(150,18,dtype=torch.long)
    draw[:,14:]=2
    return all_slots,draw.flatten()


def replay_items(q,slot,draw,single):
    if (draw==1).all():
        return items(q,1,slot,single)
    data=list(items(q,1,slot,single))
    # Replace only the received waveform and its matched frozen baseline.
    mask=draw==2
    for k,v in enumerate(q["raw"][2]):
        data[k][:72].view(2,36,-1)[:,mask.cuda()]=v[:,slot[mask]].cuda()
    return tuple(data)


def field_optimizer(model):
    return torch.optim.AdamW(model.editor.field.parameters(),lr=.0002,weight_decay=.001,fused=True)


def gain_optimizers(model):
    return [torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.002,fused=True)
            for h in model.editor.gains]


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key).eval().cuda()
    cfg=config(key)
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    selected=ids_for(side)
    bank=[cache(side,i,selected[i]) for i in range(SHARDS)]
    opt=field_optimizer(model)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    gen=torch.Generator().manual_seed(SEED)
    steps=0
    history=[]
    used=[]
    model.editor.field.train()
    for epoch in range(4+int(cfg["replay"]!="off")):
        total=torch.zeros(len(FIELDS),device="cuda")
        if epoch==4:
            for group_params in opt.param_groups:
                group_params["lr"]=.00004
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.000005)
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            block=(epoch+j)%4 if epoch<4 else 0
            q=bank[j][block]
            if epoch==4:
                order,draw=replay_slots(q["ids"],gen,cfg["replay"]=="hard")
                used.append(q["ids"][order])
            else:
                used.append(q["ids"])
            for slot,single in batches(gen):
                data=(items(q,0,slot,single) if epoch<4 else
                      replay_items(q,order[slot],draw[slot],single))
                record=generator_step(model,key,opt,reader,project,side,data)
                sched.step()
                steps+=1
                total+=record
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,record[0].item(),round(time.monotonic()-start,2),flush=True)
        history.append((total/600).tolist())
    ids=torch.cat(used)
    scenes=torch.bincount(ids[:,3])
    expected=torch.tensor([2,2,4,2,2,6])*4800
    if cfg["replay"]!="off":
        expected+=1200*torch.tensor([1,1,6,1,1,8] if cfg["replay"]=="hard" else [2,2,4,2,2,6])
    if steps!=metadata(side,key)["steps"] or ids[:,0].unique().numel()!=4800 or not torch.equal(scenes,expected):
        raise ValueError("Generator coverage mismatch")
    model.editor.field.requires_grad_(False).eval()
    elapsed=time.monotonic()-start
    optimizers=gain_optimizers(model)
    schedules=[torch.optim.lr_scheduler.CosineAnnealingLR(opt,ADAPT,eta_min=.00005) for opt in optimizers]
    log=[]
    gain_ids=[]
    model.editor.gains.train()
    gen.manual_seed(SEED+7)
    for j in torch.randperm(SHARDS,generator=gen).tolist():
        q=bank[j][4]
        gain_ids.append(q["ids"][::18,0])
        bucket=[]
        for slot,single in batches(gen):
            bucket.append(adapt_step(model,optimizers,reader,project,side,items(q,0,slot,single)))
            for schedule in schedules:
                schedule.step()
        log.append(torch.stack(bucket).mean(0).tolist())
        print("GAIN",side,key,j,log[-1][0],log[-1][6],flush=True)
    if (not np.isfinite(log).all() or any(t.last_epoch!=ADAPT for t in schedules)
            or torch.cat(gain_ids).unique().numel()!=1200
            or torch.cat([ids[:,0],*gain_ids]).unique().numel()!=6000):
        raise ValueError("Gain fitting failed or physical overlap")
    reader.close()
    guard.end_reader(ref)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    counts=dict(U=dict(packets=4800,unique=steps*72,noise_pairs=steps*36,clean=steps*2,
                       corrupt=steps*72,scenes=(2*scenes).tolist()),
                receiver_slots=torch.bincount(ids[:,1]).tolist(),
                adapters=dict(packets=1200,observations=44400,heads=2))
    params=sum(p.numel() for p in model.parameters())
    per=sum(p.numel() for p in model.editor.parameters())
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,gains=log,
               params=params,trainable=per,pack_params=params,seconds=seconds,peak_MiB=peak,
               field_seconds=elapsed,adapter_seconds=seconds-elapsed))
        print("FROZEN",side,k,flush=True)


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
    data=(obs,a,signal,quiet,clean)
    model.editor.field.requires_grad_(False)
    with torch.no_grad():
        projected=project(obs[:12])
        mag=spectrum(side,reader.r.response,projected)
        if side=="wisig":
            chosen=reader.r.response.components(projected)["selected_delay_samples"]*16
            torch.testing.assert_close(mag.argmax(-1)[:,0].float(),chosen)
        else:
            z=projected.flatten(0,1)
            c=reader.r.response
            raw=torch.complex(z[:,0],z[:,1])
            gain=torch.fft.fft(raw*c.chirp.to(raw.dtype).conj(),n=c.fft_size).abs().amax(-1)/c.samples
            quality=gain.square()/raw.abs().square().mean(-1).clamp_min(1.e-12)
            torch.testing.assert_close(quality,c.components(z)["quality"],rtol=.0002,atol=.00001)
    fitlog=adapt_step(model,gain_optimizers(model),reader,project,side,data)
    if (step[-1]<=0 or not fitlog.isfinite().all() or any(p.grad is not None for p in model.parent.parameters())
            or not (fitlog[[2,8]]>0).all()):
        raise ValueError("Incorrect isolated gradients")
    reader.close()
    with torch.no_grad():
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
