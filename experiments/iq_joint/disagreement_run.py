"""Conditional disagreement, multiband recovery and two-way counterfactual supervision."""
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
from counter_filter_run import tile_targets,protection,verify_pair,teacher
import disagreement as m
from disagreement import ARMS,Recovery,choose,first,group,origin,N,config,rms
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import normalized_target,energy,batches
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261220-phase1-iq-disagreement-wisig-lora-m320-r156"
SEED=2026124401
STEPS=600
FIELDS=("loss","wave","identity","preserve","drift","pairs","center","imbalance","support","physical_cost",
        "guard","direction","state_ce","state_accuracy","rank","damage_error","contribution","regression",
        "branch","transfer","accepted","rejected","reliable","fix","harm","change","injection_rms",
        "scale_average","scale_spread","freq","time","gradient")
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


def weighted_group(value,mask,weight):
    return (value*mask*weight).sum()/mask.sum().clamp_min(1.)


def state_loss(logp,status,weight,cfg):
    """Natural and equal-frequency controls for a flat or factorized head."""
    if not cfg["conditional"]:
        value=F.nll_loss(logp,status,reduction="none")
        if not cfg["balanced"]:
            return (value*weight).mean()
        masks=F.one_hot(status,4).to(value.dtype)
        counts=masks.sum(0)
        totals=((value*weight)[:,None]*masks).sum(0)
        return (totals/counts.clamp_min(1.)).sum()/(counts>0).sum().clamp_min(1)
    diff=(status==1)|(status==2)
    def binary(score,pos,mask):
        cost=F.binary_cross_entropy_with_logits(score,pos.float(),reduction="none")
        if not cfg["balanced"]:
            return weighted_group(cost,mask,weight)
        return .5*(weighted_group(cost,mask&pos,weight)+weighted_group(cost,mask&~pos,weight))
    split=torch.logaddexp(logp[:,1],logp[:,2])-torch.logaddexp(logp[:,0],logp[:,3])
    # All three terms use only observations that can answer their question.
    return .5*binary(split,diff,torch.ones_like(diff))+binary(
        logp[:,1]-logp[:,2],status==1,diff)+.5*binary(logp[:,3]-logp[:,0],status==3,~diff)


def twin_rank(logp,relative,weight):
    # The two realizations have one physical packet, channel, and target class.
    score=logp[:72,1]-logp[:72,2]
    target=relative[:36]-relative[36:72]
    trust=torch.minimum(weight[:36],weight[36:72])
    scale=target.abs().clamp(max=1.)
    return (F.softplus(-target.sign()*(score[:36]-score[36:72]))*trust*scale).mean()


def projection_target(a,bands,quiet):
    """Regularized complex fit of the realized response lost to noise within each tile."""
    x=bands.reshape(len(a),3,16,-1).transpose(1,2)
    y=((quiet-a)/rms(a)).reshape(len(a),16,-1,1)
    lhs=x.conj()@x.transpose(2,3)/x.size(-1)
    rhs=x.conj()@y/x.size(-1)
    eye=torch.eye(3,dtype=lhs.dtype,device=a.device)
    beta=torch.linalg.solve(lhs+.04*eye,rhs).squeeze(-1).transpose(1,2)
    return torch.cat((beta.real,beta.imag),1).clamp(-m.LIMIT,m.LIMIT)


@torch.no_grad()
def prepare_targets(reader,project,side,data,state):
    y,a,_,q,_=data
    relative=margin(old.readout(reader,project,side,y)[0],state[3])-state[8]
    quiet=normalized_target(side,q,a)
    return tile_targets(data),relative,projection_target(a,state[1][4],quiet)


def contribution(now,before,weight):
    return (weight*(F.relu(before-now-.005)*(before>0)+
            (F.softplus(-now)-F.softplus(-before))*(before<=0))).mean()


def verified_cost(kind,coeff,desired,ok,bad):
    # An explicit veto acts only on repeatably harmful actions.
    valid=bad if kind=="veto" else ok if kind=="imitate" else (ok|bad)
    dist=((coeff[:72]-desired)/m.LIMIT).square().mean((1,2))
    return (dist*valid).sum()/(valid.sum()+3.)


@torch.no_grad()
def verify(reader,project,side,a,state,other,without,before):
    _,features,goal,labels=state[:4]
    proposal,source=other
    if not torch.equal(source,labels[:72]):
        raise ValueError("Different packet order across draws")
    change=m.synthesize(a[:72],features[4][:72],proposal)
    alt=without[:72]+change
    z=old.readout(reader,project,side,alt)[0]
    delta=margin(z,labels[:72])-before[:72]
    scale=rms(a[:72])
    e0=energy((without[:72]-goal[:72])/scale)
    e1=energy((alt-goal[:72])/scale)
    accept,reject=verify_pair(delta,(e0-e1)/(e0+.002),state[10][:72])
    return proposal*accept[:,None,None],accept,reject


def loss_for(head,reader,project,side,a,state,targets,peer=None):
    d,features,goal,labels,trust,prior_scores,h,base_feat,baseline,raw_ok,weight,_,_=state
    tile,relative,ideal=targets
    cfg=head.cfg
    change,w,_,injected,logp,damage,mult,coeff,physical=head.details(a,d,features)
    scale=rms(a)
    error=(a-goal)/scale
    wave=((energy(error+change/scale)-energy(error))/(energy(error)+.02)).mean()+6.*energy(change/scale).mean()
    z,_,candidate=prior.readout(reader,project,side,a+change)
    now=margin(z,labels)
    good=prior_scores.argmax(1)==labels
    identity=(trust*(F.softplus(-now)-F.softplus(-baseline))).mean()
    preserve=(trust*F.relu(baseline.clamp(0.,2.)-now-.015)*good).mean()
    bias=drift(z,prior_scores,labels)
    pairs=old.pair_cost(z,prior_scores,labels)
    center,imbalance,support,_=pair_losses(z,prior_scores,labels,weight)
    with torch.no_grad():
        base=margin(old.readout(reader,project,side,a+change-physical)[0],labels)
    phys=contribution(now,base,weight)
    loss=wave+.30*identity+.32*preserve+.25*bias+.09*pairs
    loss=loss+.35*center+1.20*imbalance+.30*phys
    zero=wave.new_zeros(())
    guard=direction=state_ce=damage_error=rank=oracle=accuracy=zero
    transfer=accepted=rejected=branch=action=zero
    if cfg["protect"]:
        guard=protection(now,baseline,good,raw_ok,weight)
        loss=loss+.55*guard
    if cfg["adaptive"]:
        # U identity is hidden. These are equalities with the frozen clean prediction.
        active=.5*(trust+weight) if cfg["soft_trust"] else weight
        status=2*good.long()+raw_ok.long()
        state_ce=state_loss(logp,status,active,cfg)
        loss=loss+.018*state_ce
        accuracy=(logp.argmax(1)==status).float().mean()
        if cfg["noise_rank"]:
            rank=twin_rank(logp,relative,active)
            loss=loss+.015*rank
        if cfg["simulator_targets"]:
            damage_error=F.smooth_l1_loss(damage,tile,beta=.10)
            loss=loss+.08*damage_error
        if cfg["directional"]:
            # Keep the anchor's unique evidence and ask for an increase on raw-only hits.
            guard=protection(now,baseline,good,raw_ok,active)
            gap=F.softplus(-now)-F.softplus(-baseline)
            direction=weighted_group(gap,~good&raw_ok,active)
            loss=loss+.35*guard+.035*direction
        if cfg["raw_contribution"]:
            without=(a+change-injected).detach()
            with torch.no_grad():
                before=margin(old.readout(reader,project,side,without)[0],labels)
            action=contribution(now,before,weight)
            loss=loss+.30*action
            if cfg["transfer"]!="none":
                desired,ok,bad=verify(reader,project,side,a,state,peer,without,before)
                transfer=verified_cost(cfg["transfer"],coeff,desired,ok,bad)
                loss=loss+.04*transfer
                accepted,rejected=ok.float().mean(),bad.float().mean()
        if cfg["noise_target"]:
            oracle=F.smooth_l1_loss(coeff/m.LIMIT,ideal/m.LIMIT,beta=.5)
            loss=loss+.012*oracle
        if cfg["branch_protection"]:
            # Only the branch whose substitution or removal harms a supported hit.
            delta=prior.changed_margins(reader,h,base_feat,candidate,labels)-baseline[:,None]
            joint=h+(candidate-base_feat).sum(1)
            omitted=prior.changed_margins(reader,joint,candidate,base_feat,labels)
            risk=torch.maximum(-delta,omitted-now[:,None]).amax(1)
            branch=(weight*(good&~raw_ok)*F.relu(risk-.015)).mean()
            loss=loss+.20*branch
    hit=z.detach().argmax(1)==labels
    stats=[loss,wave,identity,preserve,bias,pairs,center,imbalance,support,phys,guard,direction,
           state_ce,accuracy,rank,damage_error,action,oracle,branch,transfer,accepted,rejected,
           weight.mean(),(hit&~good).float().mean(),(~hit&good).float().mean(),
           energy(change/scale).sqrt().mean(),energy(injected/scale).sqrt().mean(),
           mult.mean(),mult.std(unbiased=False),w[:,0].mean(),w[:,1].mean()]
    return loss,torch.stack(stats).detach()


def train_batch(model,optimizers,reader,project,side,data,rng):
    state=prior.prepare(model,reader,project,side,data)
    more=previous.extra_draws(model,data,rng)
    second=prior.prepare(model,reader,project,side,more)
    a,b2=data[1],more[1]
    samples=((a,state,prepare_targets(reader,project,side,data,state)),
             (b2,second,prepare_targets(reader,project,side,more,second)))
    records=[]
    for i,(head,opt) in enumerate(zip(model.heads,optimizers,strict=True)):
        opt.zero_grad(set_to_none=True)
        targets=[None,None]
        if head.cfg["transfer"]!="none":
            targets=[teacher(head,b2,second),teacher(head,a,state)]
        diag=None
        for j,(base,inputs,target) in enumerate(samples):
            if head.cfg["draws"]==2 and j:
                break
            loss,row=loss_for(head,reader,project,side,base,inputs,target,targets[j])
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
