"""Matched refit on the six frozen R142 generators. All supervision is same-side source only."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import reward_field as m
import margin_components_run as last
import complex_wave_run as previous
import edit_risk_run as risk
from reward_field import ARMS,Recovery,choose,first,group,N,generator
from margin_components_run import old,stored,replay,pair_penalty
from complex_wave_run import load_source,items,batches,support
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,load,policy

RUN="20261219-phase1-iq-reward-field-wisig-lora-m96-r143"
SHARDS=8
EPOCHS=4
SEED=2026123701
BATCH=74
STEPS=2400
FIELDS=("loss","cross_entropy","drift","pair","trust","reward","predicted","positive",
        "spectral","local","active","fix","nonpositive_fix","harm","grad")
evaluate=partial(risk.evaluate,selector=m.select,actions=N)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    lead=generator(key)
    parent=last.metadata(side,lead)
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,redraw=parent["redraw"],draw_seed=parent["draw_seed"],
                reader_seed=parent["reader_seed"],parent="PDV4",generator=lead,
                sources=parent["sources"]+[(b.RUNS/last.RUN/side/lead/"final.pt").as_posix()],
                packets=1200,bank=parent["bank"],epochs=EPOCHS,steps=STEPS,
                updates=STEPS if key==first(key) else 0,policy_updates=STEPS,batch=BATCH,
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False,
                generator_updated=False,paired=True,choices=N+1,rule=m.RULES[ARMS.index(key)%N])


def assemble(side,key):
    lead=generator(key)
    path=b.RUNS/last.RUN/side/lead
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in last.metadata(side,lead).items()):
        raise ValueError("Mismatched frozen generator or source contract")
    base=load(path/"final.pt",last.Recovery(lead,b.N[side]))
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],base)


def independent(q):
    # Class distribution from four observations in the opposite noise half.
    logits=torch.stack([epoch[2] for epoch in q["epochs"]])
    if logits.shape[:3]!=(4,2,2700):
        raise ValueError("Incorrect paired bank")
    return logits.softmax(-1).mean(0).flip(0)


def soft_support(logits):
    # Class-wise support against the strongest other class.
    values,labels=logits.topk(2,dim=-1)
    mask=F.one_hot(labels[...,0],logits.size(-1)).bool()
    rival=torch.where(mask,values[...,1:2],values[...,:1])
    return (2.*(logits-rival)).sigmoid()


def targets(prior,actions,teacher,reliability,other):
    confidence,label=teacher.softmax(1).max(1)
    source=prior.argmax(1)
    correct=actions.argmax(2)==label[:,None]
    match=(source==label)[:,None]
    fix=correct&~match
    harm=~correct&match
    soft=support(actions,label[:,None])-support(prior,label)[:,None]
    delta=.5*(soft+fix.float()-harm.float())
    trust=confidence.square()*reliability*(.15+.85*reliability)
    weight=trust[:,None]
    discount=weight*delta
    penalty=(1.-weight)*(support(prior,source)[:,None]-support(actions,source[:,None])).relu()
    # One action can improve the clean match while reducing old-class confidence.
    # Only hard losses of an existing match receive an additional charge in 'flip'.
    strict=discount-penalty
    agree=discount-penalty*match
    flip=(.25+.75*weight)*delta-.25*penalty*harm
    ref=.5*(teacher.softmax(1)+other)
    top=ref.gather(1,actions.argmax(2))-ref.gather(1,source[:,None])
    shift=((soft_support(actions)-soft_support(prior)[:,None])*ref[:,None]).sum(2)
    consensus=.5*(top+shift)
    rewards=torch.stack((delta,discount,strict,agree,flip,consensus,consensus,consensus),1)
    return rewards.clamp(-1.,1.),trust,fix,harm


def drift_cost(weights,prior,actions):
    # Interpolate the four endpoint posteriors to estimate receiver-batch shift.
    # No class IDs or targets are fixed in this penalty.
    u,v=weights.unbind(-1)
    factors=torch.stack((u*(1.-v),(1.-u)*v,u*v),1)
    change=actions.softmax(-1)-prior.softmax(-1)[:,None]
    return .5*(factors[:,:,None]*change).sum(1).mean(0).abs().sum()


@torch.no_grad()
def measure(model,reader,project,side,q,opposite,epoch,slot,single):
    y,a,s,_,_,teacher,_,prior,_,_,reliable=items(q,epoch,slot,single)
    other=torch.cat((opposite[:,slot].flatten(0,1).cuda(),teacher[-2:].softmax(1)))
    edits,features,*_=model.parent.editor.components(y,a)
    waves=a[:,None]+torch.cat((edits,edits.sum(1,keepdim=True)),1)
    logits=torch.cat([b.forward(reader,project(z),side)[0] for z in
                      waves.flatten(0,1).split(64 if side=="lora" else 256)])
    actions=logits.reshape(len(a),3,-1)
    rewards,trust,fix,harm=targets(prior,actions,teacher,reliable,other)
    levels=(replay.blocks(y-s)/(replay.blocks(s)+1.e-6)).log1p().clamp_max(5.)
    return features,prior,actions,rewards,trust,fix,harm,levels


def objective(model,batch):
    features,prior,actions,rewards,trust,fix,harm,levels=batch
    scores=model.scores(features)
    mass=torch.stack((1.-rewards.abs(),rewards.relu(),(-rewards).relu()),3)
    ce=-(mass*scores.log_softmax(-1)).sum(3).mean((0,2))
    weights=m.fractions(scores)
    zero=ce.new_zeros(())
    drift=torch.stack([zero]*6+[drift_cost(weights[:,i],prior,actions) for i in (6,7)])
    paired=torch.stack([zero]*7+[pair_penalty(scores[:72,7],rewards[:72,7],levels[:72])])
    losses=ce+.25*drift+.5*paired
    with torch.no_grad():
        _,win,loss=scores.softmax(-1).unbind(-1)
        avg=lambda v:v.float().mean((0,2))
        common=lambda v:v.float().mean().expand(N)
        info=torch.stack((losses,ce,drift,paired,common(trust),avg(rewards),avg(win-loss),
                          avg(rewards>0),*weights.mean(0).unbind(1),(weights>0).any(-1).float().mean(0),
                          common(fix),avg(fix[:,None]&(rewards<=0)),common(harm)),1)
    return losses.sum(),info


def step(model,opt,batch):
    opt.zero_grad(set_to_none=True)
    loss,info=objective(model,batch)
    loss.backward()
    norms=torch.stack([torch.nn.utils.clip_grad_norm_(p.parameters(),1.,error_if_nonfinite=True)
                       for p in model.editor])
    values=torch.cat((info,norms[:,None]),1)
    if not values.isfinite().all():
        raise FloatingPointError("Invalid action supervision")
    opt.step()
    return values


def optimizer(model):
    return torch.optim.AdamW(model.editor.parameters(),lr=.00035,weight_decay=.001,fused=True)


def smoke(side):
    key=ARMS[-N]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    slot,single=next(batches(torch.Generator().manual_seed(SEED)))
    q=load_source(side,0)
    with torch.no_grad():
        y,a,*_=items(q,0,slot,single)
        torch.testing.assert_close(model.parent.parent(y[:8]),a[:8],rtol=.001,atol=.001)
        batch=measure(model,ref,project,side,q,independent(q),0,slot,single)
        scores=model.scores(batch[0])
        torch.testing.assert_close(scores,scores[:,:1].expand_as(scores))
    values=step(model,optimizer(model),batch)
    if values[:,-1].min()<=0 or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid training derivatives")
    with torch.no_grad():
        parts=model.proposals(y[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
        results,_=evaluate(model,group(key),y[:12],ref,exact,side)
        dense,_=original_evaluate(model,group(key),y[:12],ref,exact,side,selector=choose)
        for actual,expected in zip(results,dense,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,values[:,-1].tolist(),torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key)
    model.parent.editor.cuda()
    model.editor.train().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    bank=[load_source(side,i) for i in range(SHARDS)]
    opposite=[independent(q) for q in bank]
    ids=torch.cat([q['ids'] for q in bank])
    scenes=torch.bincount(ids[:,3]).tolist()
    if (len(ids)!=21600 or ids[:,0].unique().numel()!=1200 or ids[:,0].min()<b.ROLES[side][0]
            or torch.bincount(ids[:,1]).tolist()!=[4320]*5 or scenes!=[2400,2400,4800,2400,2400,7200]):
        raise ValueError("Incomplete source coverage")
    opt=optimizer(model)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    steps=0
    history=[]
    for epoch in range(EPOCHS):
        total=torch.zeros((N,len(FIELDS)),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            for slot,single in batches(gen):
                batch=measure(model,ref,project,side,bank[j],opposite[j],epoch,slot,single)
                values=step(model,opt,batch)
                sched.step()
                steps+=1
                total+=values
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,values[:,0].tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/600).tolist())
    guard.end_reader(ref)
    if steps!=STEPS:
        raise ValueError("Incomplete policy training")
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    counts=dict(U=dict(packets=1200,unique=43200*EPOCHS,noise_pairs=21600*EPOCHS,
                       clean=1200*EPOCHS,corrupt=43200*EPOCHS,scenes=[2*i for i in scenes]),
                receiver_slots=torch.bincount(ids[:,1]).tolist(),sequence_targets=EPOCHS)
    for i,k in enumerate(group(key)):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        params=sum(p.numel() for p in model.parent.parameters())
        per=sum(p.numel() for p in model.editor[i].parameters())
        b.save(dest/"frozen.json",dict(metadata(side,k),history=[t[i] for t in history],fields=FIELDS,
               params=params+per,trainable=per,pack_params=params+N*per,seconds=seconds,peak_MiB=peak))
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
