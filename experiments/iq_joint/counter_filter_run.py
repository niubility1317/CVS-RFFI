"""Blind local filtering with frozen branch and simulator supervision."""
import sys,time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin_run as old
import conditional_residual_run as prior
import margin_release_run as previous
from balanced_modes_run import pair_losses
import counter_filter as m
from counter_filter import ARMS,Recovery,choose,first,group,origin,N,config,rms
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import energy,batches
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261220-phase1-iq-counter-filter-fix-wisig-lora-m320-r155"
SEED=2026124401
STEPS=600
FIELDS=("loss","wave","identity","preserve","drift","pairs","base_only","both_hit","raw_only","both_miss",
        "seq","tf","pa","response","twin","guard","history","support","supplement","state_ce",
        "state_accuracy","damage_error","contribution","branch","interaction","transfer","accepted","rejected",
        "reliable","fix","harm","change","filter_rms","scale_average","scale_spread","freq","time","gradient")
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


def tile_targets(data):
    """Four local continuous targets from the exact channel and one noise realization."""
    y,a,s,quiet,_=data
    def tile(x):
        return x.reshape(len(y),16,-1)
    noise=tile(y-s)
    residual=tile(a-quiet)
    en=energy(noise)
    cross=(noise*tile(s).conj()).mean(-1)/(en*energy(tile(s))+1.e-12).sqrt()
    return torch.stack((en/(en+energy(tile(s))+1.e-8),
                        energy(residual)/(energy(residual)+energy(tile(quiet))+1.e-8),
                        cross.real,cross.imag),1).detach()


def history_loss(z,p,memory):
    """Past batches can supply a missing ordering but never gradients or labels."""
    p,z=p[:72],z[:72]
    left,right=torch.triu_indices(p.size(1),p.size(1),1,device=p.device)
    pair=p.topk(2,dim=1).indices
    def mask(i,j):
        return (pair[:,0,None]==i)&(pair[:,1,None]==j)
    valid=torch.stack((mask(left,right),mask(right,left))).float()
    shift=z-p
    gap=shift[:,right]-shift[:,left]
    num=(valid*gap[None]).sum(1)
    cnt=valid.sum(1)
    past=torch.stack(memory).sum(0) if memory else torch.zeros_like(valid[:,:2])
    total=past[:,1]+cnt
    both=(total>0).all(0)
    one=(cnt>0).sum(0)==1
    active=both&one
    # Equal weight for the two orderings. Keep the live direction differentiable.
    value=torch.where(cnt>0,num/cnt.clamp_min(1.),past[:,0]/past[:,1].clamp_min(1.))
    penalty=(value.mean(0).square()*active).sum()/active.sum().clamp_min(1)
    memory.append(torch.stack((num.detach(),cnt),1))
    if len(memory)>8:
        del memory[0]
    return penalty,active.float().mean()


def protection(now,baseline,good,raw_ok,weight):
    # Average over observations, preserving the actual prevalence of each stratum.
    switch=good&~raw_ok
    near=(1.-baseline.detach().clamp(0.,1.))
    loss=F.relu(baseline.clamp(0.,2.)-now-.003)
    return (weight*switch*(1.+near)*loss).mean()


def verify_pair(delta,benefit,weight):
    """No cross-noise imitation without two consistent recipient draws."""
    ok=(weight>.5)&(delta>.002)&(benefit>-.002)
    bad=((weight>.5)&(delta<-.002))|((benefit<-.01)&(delta<=.002))
    accept=ok.view(2,36).all(0)
    reject=bad.view(2,36).all(0)
    return accept.repeat(2),reject.repeat(2)


@torch.no_grad()
def teacher(head,a,state):
    d,features,_,labels=state[:4]
    coeff=head.details(a,d,features)[7][:72]
    return coeff.reshape(2,36,*coeff.shape[1:]).mean(0).repeat(2,1,1),labels[:72]


@torch.no_grad()
def verify(reader,project,side,a,state,other,without,before):
    _,features,goal,labels=state[:4]
    proposal,source=other
    if not torch.equal(source,labels[:72]):
        raise ValueError("Different physical-packet order across draws")
    change=m.apply_taps(a[:72],features[4][:72],proposal,False)
    alt=without[:72]+change
    z=old.readout(reader,project,side,alt)[0]
    delta=margin(z,labels[:72])-before[:72]
    scale=rms(a[:72])
    e0=energy((without[:72]-goal[:72])/scale)
    e1=energy((alt-goal[:72])/scale)
    accept,reject=verify_pair(delta,(e0-e1)/(e0+.002),state[10][:72])
    return proposal*accept[:,None,None],accept,reject


def loss_for(head,i,reader,project,side,a,state,target,memory,peer=None):
    d,features,goal,labels,trust,prior_scores,h,base_feat,baseline,raw_ok,weight,teach,level=state
    cfg=head.cfg
    change,w,extra,filtered,logits,damage,mult,coeff,physical=head.details(a,d,features)
    scale=rms(a)
    error=(a-goal)/scale
    wave=((energy(error+change/scale)-energy(error))/(energy(error)+.02)).mean()+6.*energy(change/scale).mean()
    z,_,candidate=prior.readout(reader,project,side,a+change)
    now=margin(z,labels)
    good=prior_scores.argmax(1)==labels
    legacy=cfg["base"]=="physical"
    confidence=trust if legacy else .25*trust+.75*weight
    identity=(confidence*(F.softplus(-now)-F.softplus(-baseline))).mean()
    preserve=(confidence*F.relu(baseline.clamp(0.,2.)-now-.015)*good).mean()
    bias=drift(z,prior_scores,labels)
    pairs=old.pair_cost(z,prior_scores,labels)
    loss=wave+.30*identity+.32*preserve+.25*bias+.09*pairs
    split=prior.strata_cost(now,baseline,good,raw_ok,weight)
    zero=wave.new_zeros(())
    twin=branch=contribution=interaction=guard=state_ce=damage_error=history=supplement=zero
    transfer=accepted=rejected=accuracy=zero
    layers=wave.new_zeros(4)
    if not legacy:
        loss=loss+.13*split[0]+.05*split[1]+.06*split[2]+.07*split[3]
        twin,_,_=prior.twin_cost(reader,project,side,a,d,w,extra,goal,now,labels,weight,level,
                                  clean_controls=0 if len(a)==72 else 2)
        loss=loss+.06*twin
        delta=prior.changed_margins(reader,h,base_feat,candidate,labels)-baseline[:,None]
        layers,_,_=previous.branch_loss(8,baseline,now,good,weight,delta,teach)
        loss=loss+.38*layers.mean()
        if cfg["branch_protection"]:
            # Penalize the worst single branch and the effect of removing it
            # from the full candidate only on reliable prior-only hits.
            joint=h+(candidate-base_feat).sum(1)
            omitted=prior.changed_margins(reader,joint,candidate,base_feat,labels)
            risk=torch.maximum(-delta,omitted-now[:,None]).amax(1)
            branch=(weight*(good&~raw_ok)*F.relu(risk-.015)).mean()
            loss=loss+.20*branch
    center,imbalance,support,_=pair_losses(z,prior_scores,labels,weight)
    if legacy:
        loss=loss+.35*center
    loss=loss+1.20*imbalance
    if cfg["protect"]:
        guard=protection(now,baseline,good,raw_ok,weight)
        loss=loss+.55*guard
    if cfg["pair_memory"]:
        history,supplement=history_loss(z,prior_scores,memory)
        loss=loss+.60*history
    if cfg["adaptive"]:
        status=2*good.long()+raw_ok.long()
        accuracy=(logits.argmax(1)==status).float().mean()
        state_ce=(F.cross_entropy(logits,status,reduction="none")*weight).mean()
        damage_error=F.smooth_l1_loss(damage,target,beta=.10)
        if cfg["state_supervision"]:
            loss=loss+.018*state_ce
        if cfg["noise_supervision"]:
            loss=loss+.08*damage_error
    if legacy or cfg["contribution"]:
        without=(a+change-(physical if legacy else filtered)).detach()
        with torch.no_grad():
            before=margin(old.readout(reader,project,side,without)[0],labels)
        contribution=(weight*(F.relu(before-now-.005)*(before>0)+
                      (F.softplus(-now)-F.softplus(-before))*(before<=0))).mean()
        loss=loss+.30*contribution
        if cfg["interaction"]:
            with torch.no_grad():
                alone=margin(old.readout(reader,project,side,a+filtered)[0],labels)
                best=torch.maximum(before,torch.maximum(alone,baseline)).clamp(max=2.)
            interaction=(weight*F.relu(best-now-.01)).mean()
            loss=loss+.22*interaction
        if cfg["transfer"]:
            desired,ok,bad=verify(reader,project,side,a,state,peer,without,before)
            dist=((coeff[:72]-desired)/.012).square().mean((1,2))
            valid=(ok|bad).float()
            transfer=(dist*valid).sum()/(valid.sum()+3.)
            loss=loss+.04*transfer
            accepted,rejected=ok.float().mean(),bad.float().mean()
    hit=z.detach().argmax(1)==labels
    stats=[loss,wave,identity,preserve,bias,pairs,*split,*layers,twin,guard,history,support,supplement,
           state_ce,accuracy,damage_error,contribution,branch,interaction,transfer,accepted,rejected,
           weight.mean(),(hit&~good).float().mean(),(~hit&good).float().mean(),
           energy(change/scale).sqrt().mean(),energy(filtered/scale).sqrt().mean(),
           mult.mean(),mult.std(unbiased=False),w[:,0].mean(),w[:,1].mean()]
    return loss,torch.stack(stats).detach()


def train_batch(model,optimizers,reader,project,side,data,rng,memories):
    state=prior.prepare(model,reader,project,side,data)
    more=previous.extra_draws(model,data,rng)
    second=prior.prepare(model,reader,project,side,more)
    a,b2=data[1],more[1]
    samples=((a,state,tile_targets(data)),(b2,second,tile_targets(more)))
    records=[]
    for i,(head,opt) in enumerate(zip(model.heads,optimizers,strict=True)):
        opt.zero_grad(set_to_none=True)
        targets=[None,None]
        if head.cfg["transfer"]:
            targets=[teacher(head,b2,second),teacher(head,a,state)]
        diag=None
        for j,(base,inputs,target) in enumerate(samples):
            if head.cfg["draws"]==2 and j:
                break
            loss,row=loss_for(head,i,reader,project,side,base,inputs,target,memories[i],targets[j])
            ratio=len(base)/146 if head.cfg["draws"]==4 else 1.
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
    memories=[[] for _ in model.heads]
    used=[]
    steps=0
    gen=torch.Generator().manual_seed(SEED+3)
    rng=torch.Generator(device="cuda").manual_seed(SEED+11)
    for j in torch.randperm(8,generator=gen).tolist():
        q=cache(side,j,selected[j])[4]
        used.append(q["ids"])
        total=torch.zeros(N,len(FIELDS),device="cuda")
        for slot,single in batches(gen):
            record=train_batch(model,optimizers,reader,project,side,items(q,0,slot,single),rng,memories)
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
                       torch.Generator(device="cuda").manual_seed(SEED+11),[[] for _ in model.heads])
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
