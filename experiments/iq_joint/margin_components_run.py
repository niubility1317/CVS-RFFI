"""Frozen classifier margin interventions and two independently predicted correction values."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import margin_components as m
import dynamic_replay_run as replay
import packet_diversity_run as fixed
import edit_risk_run as risk
from margin_components import ARMS,Recovery,choose,config,first,group,N,rms
from dynamic_replay_run import old,stored,branch
from band_space_data import alignment
from fingerprint_preserve import FrozenReadout,margin,SEQ,TF,PA,RESPONSE
import complex_wave_run as previous
from complex_wave_run import load_source,items,batches,normalized_target,energy,support
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from fit import export,policy
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate

RUN="20261219-phase1-iq-identity-direction-wisig-lora-m60-r142"
SHARDS=8
EPOCHS=4
SEED=2026123601
REDRAW=2026123611
BATCH=74
STEPS=EPOCHS*SHARDS*75
FIELDS=("loss","wave","identity","preservation","stable_feature","instant_feature","physics",
        "noise","control","relative_total","relative_spectral","relative_local","fix","harm",
        "joint","layers","uncertain","raw","pair_control","pair_wave","trust","grad")
evaluate=partial(risk.evaluate,selector=m.select,actions=N)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    base=replay.metadata(side,"DYN0")
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,redraw=REDRAW,draw_seed=base["draw_seed"],reader_seed=base["reader_seed"],
                parent="PDV4",sources=base["sources"],packets=1200,bank=(b.RUNS/previous.RUN/side).as_posix(),
                epochs=EPOCHS,steps=STEPS,updates=STEPS if key==first(key) else 0,batch=BATCH,
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False,
                paired=True,choices=N+1,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=branch(side,fixed,"PDV0")
    model.parent.key="PDV4"
    return model


def directional_cost(logits,prior,teacher,trust):
    # Shape B x actions x classes. A safe decision should keep its nearest
    # competitor at a distance, not chase unlimited confidence on easy cases.
    ref=teacher.argmax(1)
    label=ref[:,None]
    def gaps(t):
        return t.gather(1,label)-t
    old=gaps(prior)
    target=gaps(teacher).clamp(0.,2.)
    delta=logits.gather(2,label[:,None,:].expand(-1,logits.size(1),1))-logits
    good=(prior.argmax(1)==ref)[:,None]
    # Only protect the part already supported by both observations. If a
    # decision disagrees, preferentially repair its most competitive rivals.
    protected=torch.minimum(old.clamp_min(0.),target)
    erosion=(protected[:,None]-delta-.02).relu()
    repair=(target[:,None]-delta).relu()-(target-old).relu()[:,None]
    rivals=(prior*1.25).masked_fill(F.one_hot(ref,prior.size(1)).bool(),-torch.inf).softmax(1)
    loss=torch.where(good,.65*erosion.amax(2)+.35*(erosion*rivals[:,None]).sum(2),
                    (repair*rivals[:,None]).sum(2))
    return (trust[:,None]*loss).mean()


def mixed_outputs(reader,original,current):
    # Each additive feature already includes its native gain. The other three
    # terms are kept at their PDV4 values. No new classifier is fitted.
    indices=[SEQ,TF,PA,RESPONSE]
    diff=(current[2][:,:,indices]-original[2][:,:,indices]).mean(1)
    joined=original[1][:,None]+diff
    return reader.r.classify_features(joined.flatten(0,1)).unflatten(0,(len(diff),4))


def pair_penalty(scores,rewards,levels):
    # The two halves are matched by packet AND channel. Clean rows are excluded.
    if len(scores)%2 or len(scores)!=len(rewards) or len(levels)!=len(rewards):
        raise ValueError("Incomplete noise pair")
    _,win,harm=scores.softmax(-1).unbind(-1)
    def difference(v):
        a,b=v.chunk(2)
        return a-b
    value=difference(win-harm)
    actual=difference(rewards.detach())
    local=difference(levels).abs().mean(1,keepdim=True)
    # Weight disagreement of the two realizations, including local power changes.
    importance=(1.+4.*local.clamp_max(.5))*(1.+8.*actual.abs())
    return (importance*F.smooth_l1_loss(value,actual,beta=.04,reduction="none")).mean()


def paired_wave(edits,a,reference_wave,levels):
    # The clean packet and noiseless channel are common within each pair.
    # Cancel the difference attributable to the two actual noise realizations.
    def diff(v):
        l,r=v.chunk(2)
        return l-r
    gap=diff((a-reference_wave)/rms(a))
    shift=diff(edits/rms(a))
    weight=1.+diff(levels).abs().clamp_max(1.)
    base=replay.blocks(gap)
    after=replay.blocks(gap+shift)
    return (weight*(after-base)/(base+.02)).mean()


def objective(side,key,net,reader,project,data,pairs):
    y,a,s,quiet,x,teacher,clean,prior,reference,center,reliability=data
    cfg=config(key)
    scale=rms(a)
    target=normalized_target(side,x,a)
    edits,decision,stationary,instant,level=net(y,a)
    change=edits.sum(1)
    z=a+change
    original=energy((a-target)/scale)
    size=energy(edits/scale[:,None])
    total=energy(change/scale)
    wave=((energy((z-target)/scale)-original)/(original+.02)+8*total+size.sum(1)).mean()
    common=(clean-center).mean(1)
    local=(center-reference).mean(1)
    slow=F.smooth_l1_loss(stationary,common*8.)
    fast=F.smooth_l1_loss(instant,local*8.)
    reference_wave=normalized_target(side,quiet,a)
    def movement(gap,v):
        base=energy(gap)
        return (energy(gap+v/scale)-base)/(base+.02)
    physics=(movement((reference_wave-target)/scale,edits[:,0])+
             movement((a-reference_wave)/scale,edits[:,1])).mean()
    exact_level=(replay.blocks(y-s)/(replay.blocks(s)+1.e-6)).log1p().clamp_max(5.)
    noise=F.smooth_l1_loss(level,exact_level)
    with torch.no_grad():
        # Real single-branch effects, measured on the SAME noisy draw.
        waves=[a+edits[:,0],a+edits[:,1]]
        if cfg["layerwise"]:
            waves.append(a)
        if cfg["observation"]:
            waves.append(y)
        measured=reader(project(torch.cat(waves)))
        chunks=[t.split(len(y)) for t in measured]
        left,right=chunks[0][:2]
        if cfg["layerwise"]:
            anchor=[t[2] for t in chunks]
    full=reader(project(z))
    logits=full[0]
    updated=F.normalize(full[2][:,:,SEQ],dim=-1)
    before=1.-(reference*clean).sum(2).mean(1)
    after=1.-(updated*clean).sum(2).mean(1)
    seq=(after-before)/(before.clamp_min(0.)+.03)
    label=teacher.argmax(1)
    gap=margin(prior,label)
    now=margin(logits,label)
    confidence=teacher.softmax(1).amax(1)
    reward=(now-gap).tanh()*torch.exp(-gap.relu()/2.)
    harm=(gap>=0)*(-.01-now+gap).relu()/(1.+gap.abs())
    trust=confidence*(.15+.85*reliability)
    if cfg["uncertain"]:
        trust=trust*reliability*confidence
    identity=(trust*(.35*seq-.12*reward+.3*harm)).mean()
    source=prior.argmax(1)
    safe=margin(prior,source)
    erosion=(safe-margin(logits,source)-.01).relu()/(1.+safe)
    protect=(erosion*(.25+.75*(source==label).float())).mean()
    zero=wave.new_zeros(())
    joint=layers=uncertain=raw=paired=pair_wave=zero
    if cfg["directional"]:
        joint=directional_cost(logits[:,None],prior,teacher,trust)
    if cfg["layerwise"]:
        layers=directional_cost(mixed_outputs(reader,anchor,full),prior,teacher,trust)
    if cfg["uncertain"]:
        divergence=F.kl_div(logits.log_softmax(1),prior.softmax(1),reduction="none").sum(1)
        uncertain=((1.-trust)*(divergence+erosion)).mean()
    if cfg["observation"]:
        observed=chunks[0][3]
        desired=torch.minimum(margin(observed,label),margin(teacher,label)).clamp(0.,2.)
        raw=(trust*(desired-now).relu()*(source!=label)*(observed.argmax(1)==label)).mean()
    actions=torch.stack((left,right,logits.detach()),1)
    correct=actions.argmax(2)==label[:,None]
    match=(source==label)[:,None]
    fix=correct&~match
    hurt=~correct&match
    soft=support(actions,label[:,None])-support(prior,label)[:,None]
    delta=.5*(soft+fix.float()-hurt.float())
    if cfg["uncertain"]:
        # Downweight a doubtful clean reference and charge for moving away from
        # a confident input decision, even if the reference prefers the change.
        original_prob=support(prior,source)
        loss=(original_prob[:,None]-support(actions,source[:,None])).relu()
        delta=trust[:,None]*delta-(1.-trust[:,None])*loss
    mass=torch.stack((1.-delta.abs(),delta.relu(),(-delta).relu()),2)
    control=-(mass*decision.log_softmax(-1)).sum(2).mean()
    if cfg["paired_response"] and pairs:
        pair_wave=paired_wave(edits[:pairs*2,1],a[:pairs*2],reference_wave[:pairs*2],exact_level[:pairs*2])
        paired=pair_penalty(decision[:pairs*2],delta[:pairs*2],exact_level[:pairs*2])
    loss=(wave+control+identity+.6*protect+slow+fast+.25*physics+.05*noise+
          .22*joint+.22*layers+.20*uncertain+.12*raw+.5*paired+.2*pair_wave)
    stats=torch.stack((loss,wave,identity,protect,slow,fast,physics,noise,control,total.sqrt().mean(),
                       size[:,0].sqrt().mean(),size[:,1].sqrt().mean(),fix[:,2].float().mean(),
                       hurt[:,2].float().mean(),joint,layers,uncertain,raw,paired,pair_wave,trust.mean()))
    return loss,stats.detach()


def microbatches(side,device):
    # Keep same-channel twins together even when limiting the reader batch.
    width=12 if side=="lora" else 36
    for start in range(0,36,width):
        idx=torch.arange(start,start+width,device=device)
        pair=torch.cat((idx,idx+36))
        if start+width==36:
            pair=torch.cat((pair,torch.arange(72,74,device=device)))
        yield pair,width


def accumulate(side,key,net,reader,project,data):
    n=len(data[0])
    if n!=BATCH:
        raise ValueError("Expected a full paired batch")
    record=data[0].real.new_zeros(len(FIELDS)-1)
    for idx,pairs in microbatches(side,data[0].device):
        loss,stats0=objective(side,key,net,reader,project,[v[idx] for v in data],pairs)
        weight=len(idx)/n
        (loss*weight).backward()
        record+=weight*stats0
    return record


def smoke(side):
    key=ARMS[-N]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    with torch.no_grad():
        slot,single=next(batches(torch.Generator().manual_seed(SEED)))
        data=items(load_source(side,0),0,slot,single)
        y=data[0]
        torch.testing.assert_close(model(y[:8]),data[1][:8],rtol=.001,atol=.001)
        original=reader(project(data[1][:12]))
        torch.testing.assert_close(original[0],data[7][:12],rtol=.001,atol=.001)
        baseline=mixed_outputs(reader,original,original)
        torch.testing.assert_close(baseline,original[0][:,None].expand_as(baseline),rtol=.001,atol=.001)
    net=model.editor.train()
    values=accumulate(side,key,net,reader,project,data)
    norms=[float(torch.nn.utils.clip_grad_norm_(p.parameters(),1.,error_if_nonfinite=True))
           for p in (net.taps,net.mixer,net.stationary,net.innovation,net.guard,net.value,net.return_path)]
    if min(norms)<=0 or not values.isfinite().all() or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid training derivatives")
    torch.optim.AdamW(net.parameters(),lr=.0003).step()
    reader.close()
    with torch.inference_mode():
        model.eval()
        parts=model.proposals(y[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
    # SincNet checks tensor versions when the reader first builds its filters.
    with torch.no_grad():
        results,_=evaluate(model,group(key),y[:12],ref,exact,side)
        dense,_=original_evaluate(model,group(key),y[:12],ref,exact,side,selector=choose)
        for actual,expected in zip(results,dense,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,norms,torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.editor.train().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    bank=[load_source(side,i) for i in range(SHARDS)]
    ids=torch.cat([q['ids'] for q in bank])
    scenes=torch.bincount(ids[:,3]).tolist()
    if (len(ids)!=21600 or ids[:,0].unique().numel()!=1200 or ids[:,0].min()<b.ROLES[side][0]
            or torch.bincount(ids[:,1]).tolist()!=[4320]*5 or scenes!=[2400,2400,4800,2400,2400,7200]):
        raise ValueError("Incomplete source coverage")
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    steps=0
    history=[]
    core=[p for k,p in net.named_parameters() if not k.startswith(("guard.","value."))]
    controls=[*net.guard.parameters(),*net.value.parameters()]
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            for slot,single in batches(gen):
                data=items(bank[j],epoch,slot,single)
                opt.zero_grad(set_to_none=True)
                values=accumulate(side,key,net,reader,project,data)
                norm=torch.nn.utils.clip_grad_norm_(core,1.,error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(controls,1.,error_if_nonfinite=True)
                if not values.isfinite().all():
                    raise FloatingPointError("Invalid continuous correction loss")
                opt.step()
                sched.step()
                steps+=1
                total+=torch.cat((values,norm.reshape(1)))
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,values.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/(SHARDS*75)).tolist())
    reader.close()
    guard.end_reader(ref)
    if steps!=STEPS:
        raise ValueError("Incomplete training")
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    counts=dict(U=dict(packets=1200,unique=43200*EPOCHS,noise_pairs=21600*EPOCHS,
                       clean=1200*EPOCHS,corrupt=43200*EPOCHS,scenes=[2*i for i in scenes]),
                receiver_slots=torch.bincount(ids[:,1]).tolist(),sequence_targets=EPOCHS)
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               seconds=seconds,peak_MiB=peak))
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
