"""Fit action values on the policy split. The bank, prior and PAMF stay frozen."""
import sys,time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin_run as old
import conditional_residual_run as prior
from balanced_modes_run import pair_losses
from counter_filter_run import tile_targets
import action_control_run as prev
from action_control_run import optimizer,step,wave_cost,split_ids,redraw
import value_fit as m
from value_fit import ARMS,Recovery,choose,first,group,origin,N,config
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import batches
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261220-phase1-iq-value-fit-wisig-lora-m320-r158"
SEED=2026124601
FIELDS=("loss","regression","rank","veto","branch","reverse","simulator","wave_objective",
        "effect","predicted","hold","physical","detail","joint","gradient")
evaluate=partial(old.risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.risk.stats,actions=N)


def metadata(side,key):
    src=prev.metadata(side,origin(key))
    steps=150*config(key)["draws"]
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                source_field=src["source_field"],source_prior=origin(key),
                sources=src["sources"]+[(b.RUNS/prev.RUN/side/origin(key)/"final.pt").as_posix()],
                bank=src["bank"],physical_source=src["physical_source"],draw_seed=src["draw_seed"],
                parent="PDV4",reader_seed=src["reader_seed"],seed=SEED,steps=steps,updates=steps,
                batch=74,extra_noise_seed=SEED+11,packets=600,paired=True,choices=N,
                inherited_steps=1200,U_label_reads=0,target_reads=0,
                labelled_identity_updates=0,f_updated=False,**config(key))


def parameter_counts(model,head):
    def size(block):
        return sum(p.numel() for p in block.parameters())
    fixed=size(model.parent)+size(model.field)+size(model.bank)+size(model.anchor)
    return dict(g_params=fixed+size(head),g_trainable=size(head),pack_params=size(model),
                bank_parameters=size(model.bank),prior_parameters=size(model.anchor),
                control_parameters=size(head))


def assemble(side,key):
    lead=origin(key)
    path=b.RUNS/prev.RUN/side/lead
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in prev.metadata(side,lead).items()):
        raise ValueError("Wrong bank, hybrid control, side or training split")
    source=load(path/"final.pt",prev.Recovery(lead,b.N[side]))
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],source)


@torch.no_grad()
def targets(reader,project,side,a,parts,state):
    p,d=parts
    labels,h,base_feat,baseline=state[3],state[6],state[7],state[8]
    waves=torch.cat((a+p,a+d,a+p+d))
    scores,_,features=prior.readout(reader,project,side,waves)
    y=labels.repeat(3)
    before=(state[5].argmax(1)==labels).float()
    hit=(scores.argmax(1)==y).float().view(3,-1).T
    gap=margin(scores,y).view(3,-1).T-baseline[:,None]
    gain=.7*(gap/.12).tanh()+.3*(hit-before[:,None])
    branch=prior.changed_margins(reader,h.repeat(3,1),base_feat.repeat(3,1,1),features,y)
    branch=branch.view(3,len(a),4).transpose(0,1)-baseline[:,None,None]
    return gain,(branch/.12).tanh()


def ordinal(pred,target,weight):
    # Pair including no action, whose utility is exactly zero by definition.
    def pairs(x):
        x=F.pad(x,(1,0))
        return x[:,[0,0,0,1,1,2]]-x[:,[1,2,3,2,3,3]]
    gap=pairs(target)
    mask=gap.abs()>.05
    cost=F.softplus(-pairs(pred)*gap.sign()/.12)
    return (weight[:,None]*mask*cost).sum()/(mask.sum()+3.)


def opposite(pred,target,weight):
    left,right=target[:36],target[36:72]
    mask=((left>.05)&(right<-.05))|((left<-.05)&(right>.05))
    delta=(pred[:36]-pred[36:72])*(left-right).sign()
    quality=torch.minimum(weight[:36],weight[36:72])[:,None]
    return (quality*mask*F.softplus(-delta/.12)).sum()/(mask.sum()+3.)


def objective(reader,project,side,a,state,change):
    _,_,goal,labels,trust,prior_scores,_,_,baseline,_,weight,_,_=state
    good=prior_scores.argmax(1)==labels
    active=.5*(trust+weight)
    wave,_=wave_cost(a,goal,change)
    z=prior.readout(reader,project,side,a+change)[0]
    now=margin(z,labels)
    identity=(active*(F.softplus(-now)-F.softplus(-baseline))).mean()
    preserve=(active*F.relu(baseline.clamp(0.,2.)-now-.015)*good).mean()
    center,imbalance,_,_=pair_losses(z,prior_scores,labels,weight)
    loss=wave+.30*identity+.32*preserve+.35*center+1.20*imbalance
    return loss+.25*drift(z,prior_scores,labels)+.09*old.pair_cost(z,prior_scores,labels)


def mix_weights(cfg,prior_w,pred,risk):
    if not cfg["value_wave"]:
        pred=pred.detach()
    if risk is not None and not cfg["veto_wave"]:
        risk=risk.detach()
    return m.correction(prior_w,pred,None if risk is None else risk.sigmoid())


def loss_for(head,reader,project,side,a,state,parts,obs,target,branch,local):
    cfg=head.cfg
    pred,risk,sub,noise,delta=head.estimate(a,state[1],obs)
    active=.5*(state[4]+state[10])
    weight=active[:,None]
    zero=pred.new_zeros(())
    fit=rank=veto=aux=reverse=sim=wave=zero
    if cfg["regress"]:
        fit=(weight*F.smooth_l1_loss(pred,target,beta=.1,reduction="none")).mean()
    if cfg["rank"]:
        rank=ordinal(pred,target,active)
    if cfg["veto"]:
        veto=(weight*F.binary_cross_entropy_with_logits(
            risk,(target<-.05).float(),reduction="none")).mean()
    if cfg["branch_target"]:
        aux=(weight[:,:,None]*F.smooth_l1_loss(sub,branch,beta=.1,reduction="none")).mean()
    if cfg["reverse"]:
        reverse=opposite(pred,target,active)
    if cfg["noise_target"]:
        sim=F.smooth_l1_loss(noise,local,beta=.1)
    w=mix_weights(cfg,obs[1],pred,risk)
    if cfg["value_wave"] or cfg["residual"]:
        wave=objective(reader,project,side,a,state,m.old.mix(parts,w)+delta)
    loss=.12*fit+.025*rank+.03*veto+.06*aux+.012*reverse+.08*sim+wave
    return loss,torch.stack((loss,fit,rank,veto,aux,reverse,sim,wave,
                             target.mean(),pred.mean(),*w.mean(0))).detach()


def train_controls(model,opts,reader,project,side,data,start=0):
    a=data[1]
    state=prior.prepare(model,reader,project,side,data)
    with torch.no_grad():
        parts,obs=model.observe(a,*state[:2])
        gain,branch=targets(reader,project,side,a,parts,state)
        local=tile_targets(data)
    records=[]
    for i in range(start,N):
        head=model.heads[i]
        loss,row=loss_for(head,reader,project,side,a,state,parts,obs,gain,branch,local)
        grad=step(loss,head,opts[i])
        records.append(torch.cat((row,grad.view(1))))
    return torch.stack(records)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key).eval().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    selected=ids_for(side)
    split_ids(selected)
    rng=torch.Generator(device="cuda").manual_seed(SEED+11)
    gen=torch.Generator().manual_seed(SEED+3)
    model.heads.train()
    opts=[optimizer(head.parameters()) for head in model.heads]
    schedulers=[torch.optim.lr_scheduler.CosineAnnealingLR(opt,150*head.cfg["draws"],eta_min=.000025)
                for opt,head in zip(opts,model.heads,strict=True)]
    history=[[] for _ in model.heads]
    used=[]
    for epoch in range(4):
        offset=0 if epoch<2 else 18
        for j in (2*torch.randperm(4,generator=gen)+1).tolist():
            q=cache(side,j,selected[j])[4]
            if not epoch:
                used.append(q["ids"])
            total=torch.zeros((N-offset,len(FIELDS)),device="cuda")
            for slot,single in batches(gen):
                data=items(q,0,slot,single)
                if epoch:
                    data=redraw(model,data,rng)
                row=train_controls(model,opts,reader,project,side,data,offset)
                total+=row
                if not history[-1] and schedulers[0].last_epoch in (0,9):
                    print("FIT",side,key,schedulers[0].last_epoch+1,row[0,0].item(),
                          round(time.monotonic()-start,2),flush=True)
                for scheduler in schedulers[offset:]:
                    scheduler.step()
            if not total.isfinite().all():
                raise FloatingPointError("Nonfinite training statistics")
            for i,t in enumerate((total/75).tolist(),offset):
                history[i].append(t)
            print("FIT",side,key,len(history[-1])*75,float(total[:,0].mean()/75),
                  round(time.monotonic()-start,2),flush=True)
        if epoch==1:
            short_seconds=time.monotonic()-start
    reader.close()
    guard.end_reader(ref)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    ids=torch.cat(used)
    scenes=torch.bincount(ids[:,3])
    if (ids[:,0].unique().numel()!=600 or scenes.tolist()!=[v*600 for v in (2,2,4,2,2,6)]):
        raise ValueError("Source coverage mismatch")
    for i,k in enumerate(group(key)):
        draws=config(k)["draws"]
        if schedulers[i].last_epoch!=draws*150 or len(history[i])!=draws*2:
            raise ValueError("Value update mismatch")
        counts=dict(U=dict(packets=600,unique=600*18*draws,noise_pairs=600*9*draws,clean=600*draws//2,
                           corrupt=600*18*draws,scenes=(draws*scenes).tolist()),
                    receiver_slots=torch.bincount(ids[:,1]).tolist())
        params=parameter_counts(model,model.heads[i])
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history[i],fields=FIELDS,
               params=params["g_params"],trainable=params["g_trainable"],pack_params=params["pack_params"],
               seconds=short_seconds if draws==4 else seconds,group_seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def smoke(side):
    key=ARMS[-N]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    q=cache(side,1,ids_for(side)[1])[4]
    slot,single=next(batches(torch.Generator().manual_seed(SEED)))
    data=items(q,0,slot,single)
    obs=data[0]
    with torch.no_grad():
        z,h,f=prior.readout(reader,project,side,obs[:12])
        torch.testing.assert_close(h,f.sum(1),atol=.00003,rtol=.0003)
        torch.testing.assert_close(z,reader.r.classify_features(h),atol=.00003,rtol=.0003)
    split_ids(ids_for(side))
    opts=[optimizer(head.parameters()) for head in model.heads]
    refresh=redraw(model,data,torch.Generator(device="cuda").manual_seed(SEED+11))
    fitlog=train_controls(model,opts,reader,project,side,refresh)
    if (not fitlog.isfinite().all() or not (fitlog[:,-1]>0).all()
            or fitlog.shape!=(N,len(FIELDS))
            or any(p.grad is not None or p.requires_grad for block in
                   (model.parent,model.field,model.bank,model.anchor) for p in block.parameters())):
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
