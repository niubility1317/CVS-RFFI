"""Class-pair balance, learned physical modes and action transfer verified on fresh noise."""
import sys,time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin_run as old
import conditional_residual_run as prior
import margin_release_run as previous
import balanced_modes as m
from balanced_modes import ARMS,Recovery,choose,first,group,origin,N,config,rms
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import normalized_target,energy,batches
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261220-phase1-iq-balanced-modes-wisig-lora-m320-r154"
SEED=2026124401
STEPS=600
FIELDS=("loss","wave","identity","preserve","drift","pairs","base_only","both_hit","raw_only","both_miss",
        "seq","tf","pa","response","twin","shrink","pool_margin","reliable","fix","harm","change",
        "novel_size","freq","time","variation","protect_rate","recover_rate","transfer","peer_rate",
        "center","imbalance","support","exempt","accepted","rejected","mode_rms",
        "amplitude","image","cubic","ramp","gradient")
evaluate=partial(old.risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.risk.stats,actions=N)


def metadata(side,key):
    src=old.metadata(side,origin(key))
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),source_field=origin(key),
                sources=src["sources"]+[(b.RUNS/old.RUN/side/origin(key)/"final.pt").as_posix()],
                bank=src["bank"],physical_source=src["physical_source"],draw_seed=src["draw_seed"],
                parent="PDV4",reader_seed=src["reader_seed"],seed=SEED,steps=STEPS,
                updates=STEPS,batch=(146 if config(key)["draws"]==4 else 74),extra_noise_seed=SEED+11,packets=1200,paired=True,choices=N,
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False,**config(key))


def assemble(side,key):
    lead=origin(key)
    path=b.RUNS/old.RUN/side/lead
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in old.metadata(side,lead).items()):
        raise ValueError("Wrong generator history, side, weight, or source bank")
    previous=load(path/"final.pt",old.Recovery(lead,b.N[side]))
    torch.manual_seed(SEED)
    # Only retain PDV4 and the frozen two-branch field. R150 gain layers are discarded.
    return Recovery(key,b.N[side],previous)


def pair_losses(z,prior_scores,labels,weight,exempt=False):
    """Penalize common translations, preserving opposite evidence on a class pair."""
    # Identity-control packets have no channel corruption. Never treat them as
    # positive examples of a restoration or mix them into the balance estimate.
    z,p,y=z[:72],prior_scores[:72],labels[:72]
    left,right=torch.triu_indices(z.size(1),z.size(1),1,device=z.device)
    shift=z-p
    change=shift[:,right]-shift[:,left]
    keep=torch.ones_like(y,dtype=z.dtype)
    if exempt:
        benefit=margin(z.detach(),y)>margin(p,y)
        keep=keep*(~((p.argmax(1)!=y)&benefit&(weight[:72]>.5)))
    center=(change*keep[:,None]).sum(0)/keep.sum().clamp_min(1.)
    # Compute per-side means with equal directional weight and no diagonal.
    # One-sided cells are left to the all-pair term.
    pair=p.topk(2,dim=1).indices
    def masked(i,j):
        return keep[:,None]*((pair[:,0,None]==i)&(pair[:,1,None]==j)).float()
    forward,reverse=masked(left,right),masked(right,left)
    n1,n2=forward.sum(0),reverse.sum(0)
    def mean(mask):
        return (mask*change).sum(0)/mask.sum(0).clamp_min(1.)
    imbalance=.5*(mean(forward)+mean(reverse))
    support=torch.minimum(n1,n2)
    mass=support/(support+2.)
    penalty=(imbalance.square()*mass).sum()/mass.sum().clamp_min(1.)
    return center.square().mean(),penalty,(support>0).float().mean(),1.-keep.mean()


def centered_margins(reader,h,base_feat,candidate,labels):
    # Same forward margins as the native substitution. Project the derivative
    # onto the subspace orthogonal to per-branch, per-class constant offsets.
    alt=h[:,None]+(candidate-base_feat)
    logits=reader.r.classify_features(alt.flatten(0,1)).view(len(h),4,-1)
    avg=logits.mean(0,keepdim=True)
    projected=logits+(avg.detach()-avg)
    return margin(projected.flatten(0,1),labels.repeat_interleave(4)).reshape(len(h),4)


@torch.no_grad()
def peer_target(head,state):
    d,x,_,labels=state[:4]
    coeff=head.control(x)
    common=.5*(coeff[:36]+coeff[36:72])
    return common.repeat(2,1),labels[:72]


@torch.no_grad()
def supported_target(reader,project,side,a,state,other,previous):
    # Apply the held-out pair's actual action to this observation, then
    # evaluate the waveform and identity effect against the no-action candidate.
    _,_,goal,labels,_,_,_,_,_,_,trust,_,_=state
    coeff,other_labels=other
    if not torch.equal(labels[:72],other_labels):
        raise ValueError("Paired teacher sees a different clean packet order")
    y=previous[:72]
    w=y+(m.mode_basis(a[:72])*coeff[:,:,None]).sum(1)
    logits=old.readout(reader,project,side,torch.cat((y,w)))[0]
    base,applied=logits.chunk(2)
    delta=margin(applied,labels[:72])-margin(base,labels[:72])
    scale=rms(a[:72])
    before=energy((y-goal[:72])/scale)
    benefit=(before-energy((w-goal[:72])/scale))/(before+.002)
    return verify_effect(coeff,delta,benefit,trust[:72])


def verify_effect(coeff,delta,benefit,trust):
    # Accept supported changes, teach zero for harmful ones, ignore indeterminate cases.
    usable=(trust>.5)&(delta>.002)&(benefit>-.002)
    reject=((trust>.5)&(delta<-.002))|((benefit<-.01)&(delta<=.002))
    target=coeff*usable[:,None]
    return target,(usable|reject).float(),usable.float(),reject.float()


def loss_for(head,i,reader,project,side,a,state,peer=None):
    d,features,goal,labels,trust,prior_scores,h,base_feat,baseline,raw_ok,weight,teach,level=state
    cfg=config(ARMS[i])
    change,w,extra,coeff,physical=head.details(a,d,features)
    scale=rms(a)
    error=(a-goal)/scale
    wave=((energy(error+change/scale)-energy(error))/(energy(error)+.02)).mean()+6.*energy(change/scale).mean()
    z,_,candidate=prior.readout(reader,project,side,a+change)
    now=margin(z,labels)
    good=prior_scores.argmax(1)==labels
    confidence=.25*trust+.75*weight if i<8 else trust
    identity=(confidence*(F.softplus(-now)-F.softplus(-baseline))).mean()
    preserve=(confidence*F.relu(baseline.clamp(0.,2.)-now-.015)*good).mean()
    bias=drift(z,prior_scores,labels)
    pairs=old.pair_cost(z,prior_scores,labels)
    loss=wave+.30*identity+.32*preserve+.25*bias+.09*pairs
    split=prior.strata_cost(now,baseline,good,raw_ok,weight)
    twin=shrink=gap=wave.new_zeros(())
    layers=wave.new_zeros(4)
    keep=recover=torch.zeros_like(weight)
    if i<8:
        loss=loss+.13*split[0]+.05*split[1]+.06*split[2]+.07*split[3]
        twin,shrink,gap=prior.twin_cost(reader,project,side,a,d,w,extra,goal,now,labels,weight,level)
        loss=loss+.06*twin
        effect=centered_margins if i==7 else prior.changed_margins
        delta=effect(reader,h,base_feat,candidate,labels)-baseline[:,None]
        layers,keep,recover=previous.branch_loss(cfg['layer'],baseline,now,good,weight,delta,teach)
        loss=loss+.38*layers.mean()
    center,imbalance,support,exempt=pair_losses(z,prior_scores,labels,weight,i==3)
    if cfg['balance'] in ("mean","dual","exempt"):
        loss=loss+.35*center
    if cfg['balance'] in ("symmetric","dual","exempt"):
        loss=loss+1.20*imbalance
    transfer=used=accepted=rejected=wave.new_zeros(())
    no_action=(a+change-physical).detach()
    if i==14:
        remaining=(no_action-goal)/scale
        transfer=((energy(remaining+physical/scale)-energy(remaining))/(energy(remaining)+.002)).mean()
        loss=loss+.30*transfer
    if i==15:
        with torch.no_grad():
            base=margin(old.readout(reader,project,side,no_action)[0],labels)
        delta=now-base
        transfer=(weight*(F.relu(-delta-.005)*(base>0)+
                  (F.softplus(-now)-F.softplus(-base))*(base<=0))).mean()
        loss=loss+.30*transfer
    if i==19:
        target,valid,positive,negative=supported_target(reader,project,side,a,state,peer,no_action)
        dist=(coeff[:72]-target).abs().square().mean(1)/.0001
        transfer=(dist*valid).sum()/(valid.sum()+3.)
        used,accepted,rejected=valid.mean(),positive.mean(),negative.mean()
        loss=loss+.04*transfer
    hit=z.detach().argmax(1)==labels
    stats=[loss,wave,identity,preserve,bias,pairs,*split,*layers,twin,shrink,gap,weight.mean(),
           (hit&~good).float().mean(),(~hit&good).float().mean(),energy(change/scale).sqrt().mean(),
           energy(extra/scale).sqrt().mean(),w[:,0].mean(),w[:,1].mean(),w.std(2).mean(),
           (keep>0).float().mean(),(recover>0).float().mean(),transfer,used,
           center,imbalance,support,exempt,accepted,rejected,energy(physical/scale).sqrt().mean(),
           *coeff.abs().mean(0)]
    return loss,torch.stack(stats).detach()


def train_batch(model,optimizers,reader,project,side,data,rng):
    state=prior.prepare(model,reader,project,side,data)
    more=previous.extra_draws(model,data,rng)
    second=prior.prepare(model,reader,project,side,more)
    a,b2=data[1],more[1]
    records=[]
    for i,(head,opt) in enumerate(zip(model.heads,optimizers,strict=True)):
        opt.zero_grad(set_to_none=True)
        targets=[None,None]
        if i==19:
            targets=[peer_target(head,second),
                     peer_target(head,state)]
        diag=None
        for j,(base,inputs) in enumerate(((a,state),(b2,second))):
            if i<18 and j:
                break
            loss,row=loss_for(head,i,reader,project,side,base,inputs,targets[j])
            ratio=len(base)/146 if i>=18 else 1.
            (loss*ratio).backward()
            diag=row*ratio if diag is None else diag+row*ratio
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        records.append(torch.cat((diag,grad.view(1))))
    return torch.stack(records)


def optimizers_for(model):
    return [torch.optim.AdamW(head.parameters(),lr=.0006,weight_decay=.002,fused=True) for head in model.heads]


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key).eval().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    selected=ids_for(side)
    train=model.heads.train()
    optimizers=optimizers_for(model)
    schedulers=[torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000025) for opt in optimizers]
    history=[]
    used=[]
    steps=0
    gen=torch.Generator().manual_seed(SEED+3)
    rng=torch.Generator(device="cuda").manual_seed(SEED+11)
    for j in torch.randperm(8,generator=gen).tolist():
        q=cache(side,j,selected[j])[4]
        used.append(q["ids"])
        total=torch.zeros(N,len(FIELDS),device="cuda")
        for slot,single in batches(gen):
            record=train_batch(model,optimizers,reader,project,side,items(q,0,slot,single),rng)
            total+=record
            for scheduler in schedulers:
                scheduler.step()
            steps+=1
            if steps in (1,10) or steps%75==0:
                print("FIT",side,key,steps,record[-1,0].item(),round(time.monotonic()-start,2),flush=True)
        if not total.isfinite().all():
            raise FloatingPointError("Nonfinite training statistics")
        history.append((total/75).tolist())
    ids=torch.cat(used)
    scenes=torch.bincount(ids[:,3])
    if (steps!=STEPS or ids[:,0].unique().numel()!=1200 or scenes.tolist()!=[2400,2400,4800,2400,2400,7200]
            or any(t.last_epoch!=STEPS for t in schedulers)):
        raise ValueError("Source coverage or update mismatch")
    reader.close()
    guard.end_reader(ref)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    shared=sum(p.numel() for p in model.parameters() if not p.requires_grad)
    pack=sum(p.numel() for p in model.parameters())
    for i,k in enumerate(group(key)):
        trainable=sum(p.numel() for p in train[i].parameters())
        dest=b.RUNS/RUN/side/k
        draws=config(k)["draws"]
        counts=dict(U=dict(packets=1200,unique=21600*draws,noise_pairs=10800*draws,clean=1200,
                           corrupt=21600*draws,scenes=(draws*scenes).tolist()),
                    receiver_slots=torch.bincount(ids[:,1]).tolist())
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=[row[i] for row in history],fields=FIELDS,
               params=shared+trainable,trainable=trainable,pack_params=pack,seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def smoke(side):
    key=ARMS[-N]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    q=cache(side,0,ids_for(side)[0])[4]
    slot,single=next(batches(torch.Generator().manual_seed(SEED)))
    data=items(q,0,slot,single)
    obs=data[0]
    with torch.no_grad():
        z,h,f=prior.readout(reader,project,side,obs[:12])
        torch.testing.assert_close(h,f.sum(1),atol=.00003,rtol=.0003)
        torch.testing.assert_close(z,reader.r.classify_features(h),atol=.00003,rtol=.0003)
    fitlog=train_batch(model,optimizers_for(model),reader,project,side,data,
                       torch.Generator(device="cuda").manual_seed(SEED+11))
    if (not fitlog.isfinite().all() or not (fitlog[:,-1]>0).all()
            or any(p.grad is not None for p in [*model.parent.parameters(),*model.field.parameters()])):
        raise ValueError("Invalid optimizer isolation or gradient path")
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
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,fitlog[:,-1].tolist(),torch.cuda.max_memory_allocated()//2**20,flush=True)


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
