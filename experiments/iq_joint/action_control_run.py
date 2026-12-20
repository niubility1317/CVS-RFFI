"""Disjoint bank building and single-observation action learning."""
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
from counter_filter_run import tile_targets
import disagreement_run as source
import action_control as m
from action_control import ARMS,Recovery,choose,first,group,origin,N,config,rms
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import energy,batches
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261220-phase1-iq-action-control-wisig-lora-m320-r157"
SEED=2026124401
BANK_FIELDS=("loss","physical","detail","residual","oracle","increment","joint","size","gradient")
FIELDS=("loss","wave","identity","preserve","center","imbalance","state_ce","effect",
        "order","harm","sim","branch","opposite","repeated","fix","damage","size",
        "hold","physical","detail","joint","gradient")
evaluate=partial(old.risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.risk.stats,actions=N)


def metadata(side,key):
    src=old.metadata(side,origin(key))
    steps=1200 if config(key)["controller"] else 600
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),source_field=origin(key),
                sources=src["sources"]+[(b.RUNS/old.RUN/side/origin(key)/"final.pt").as_posix()],
                bank=src["bank"],physical_source=src["physical_source"],draw_seed=src["draw_seed"],
                parent="PDV4",reader_seed=src["reader_seed"],seed=SEED,steps=steps,updates=steps,
                batch=74,extra_noise_seed=SEED+11,packets=steps,paired=True,choices=N,
                bank_steps=600,control_steps=steps-600,U_label_reads=0,target_reads=0,
                labelled_identity_updates=0,f_updated=False,**config(key))


def parameter_counts(model,head):
    def size(block):
        return sum(p.numel() for p in block.parameters())
    fixed=size(model.parent)+size(model.field)
    bank=size(model.bank)
    second=size(head)
    # Revised copies replace their own generator in single-packet deployment.
    return dict(g_params=fixed+bank+(size(head.policy) if head.policy is not None else 0),
                g_trainable=bank+second,pack_params=size(model),bank_parameters=bank,
                control_parameters=second)


def assemble(side,key):
    lead=origin(key)
    path=b.RUNS/old.RUN/side/lead
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in old.metadata(side,lead).items()):
        raise ValueError("Wrong generator history, side, weight, or source bank")
    source=load(path/"final.pt",old.Recovery(lead,b.N[side]))
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],source)


def optimizer(params,lr=.0006):
    return torch.optim.AdamW(params,lr=lr,weight_decay=.002,fused=True)


def step(loss,module,opt):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return norm


def wave_cost(a,goal,change):
    scale=rms(a)
    error=(a-goal)/scale
    size=energy(change/scale)
    return (((energy(error+change/scale)-energy(error))/(energy(error)+.02)).mean()
            +6.*size.mean()),size.sqrt().mean()


def train_bank(model,opt,reader,project,side,data):
    a=data[1]
    state=prior.prepare(model,reader,project,side,data)
    d,f,goal,labels,trust,_,_,_,baseline,_,weight,_,_=state
    reference,_,oracle=source.prepare_targets(reader,project,side,data,state)
    physical=model.bank.physical
    primary,_=source.loss_for(physical,reader,project,side,a,state,(reference,None,oracle))
    with torch.no_grad():
        p=physical(a,d,f)[0]
        before=margin(old.readout(reader,project,side,a+p)[0],labels)
    v,coeff=model.bank.detail(a,f)
    raw_loss,size=wave_cost(a,goal,v)
    z=old.readout(reader,project,side,torch.cat((a+v,a+p+v)))[0]
    solo,joint=margin(z,labels.repeat(2)).chunk(2)
    active=.5*(trust+weight)
    increment=source.contribution(solo,baseline,active)
    joint_gain=source.contribution(joint,before,active)
    projection=F.smooth_l1_loss(coeff/m.LIMIT,oracle/m.LIMIT,beta=.5)
    detail=raw_loss+.35*increment+.35*joint_gain+.012*projection
    loss=primary+detail
    grad=step(loss,model.bank,opt)
    return torch.stack((loss,primary,detail,raw_loss,projection,increment,joint_gain,size,grad)).detach()


@torch.no_grad()
def action_targets(reader,project,side,a,parts,state):
    p,d=parts
    labels,baseline=state[3],state[8]
    waves=torch.cat((a+p,a+d,a+p+d))
    scores=old.readout(reader,project,side,waves)[0]
    before=(state[5].argmax(1)==labels).float()
    hit=(scores.argmax(1)==labels.repeat(3)).float().view(3,-1).T
    gap=margin(scores,labels.repeat(3)).view(3,-1).T-baseline[:,None]
    gain=.7*(gap/.12).tanh()+.3*(hit-before[:,None])
    return torch.stack((gain.relu(),(-gain).relu()),-1)


def peer_losses(values,target,weight):
    signed=(values[:,:,0]-values[:,:,1])[:72]
    u=(target[:,:,0]-target[:,:,1])[:72]
    x,y=u[:36],u[36:]
    quality=torch.minimum(weight[:36],weight[36:72])[:,None]
    opposite=((x>.05)&(y<-.05))|((x<-.05)&(y>.05))
    repeated=(x<-.05)&(y<-.05)
    diff=(signed[:36]-signed[36:])*(x-y).sign()
    order=(quality*opposite*F.softplus(-diff/.12)).sum()/(opposite.sum()+3.)
    harm=(quality*repeated*F.relu((signed[:36]+signed[36:])*.5+.05)).sum()/(repeated.sum()+3.)
    return order,harm,opposite.float().mean(),repeated.float().mean()


def retain_hits(parts,keep):
    return tuple(torch.where(keep[:,None],v.detach(),v) for v in parts)


def policy_loss(head,reader,project,side,a,state,shared,target,local):
    d,f,goal,labels,trust,prior_scores,h,base_feat,baseline,raw_ok,weight,_,_=state
    cfg=head.cfg
    good=prior_scores.argmax(1)==labels
    active=.5*(trust+weight)
    parts=head.actions(a,d,f,shared)
    if cfg["misses_only"]:
        parts=retain_hits(parts,good&(weight>.5))
    if cfg["revise_detail"] or cfg["revise_physical"]:
        target=action_targets(reader,project,side,a,parts,state)
    w,aux=head.predict(a,f,parts)
    _,logp,values,prediction=aux
    change=m.mix(parts,w)
    wave,size=wave_cost(a,goal,change)
    z,_,candidate=prior.readout(reader,project,side,a+change)
    now=margin(z,labels)
    identity=(active*(F.softplus(-now)-F.softplus(-baseline))).mean()
    preserve=(active*F.relu(baseline.clamp(0.,2.)-now-.015)*good).mean()
    center,imbalance,_,_=pair_losses(z,prior_scores,labels,weight)
    loss=wave+.30*identity+.32*preserve+.35*center+1.20*imbalance
    loss=loss+.25*drift(z,prior_scores,labels)+.09*old.pair_cost(z,prior_scores,labels)
    zero=wave.new_zeros(())
    ce=effect=order=harm=sim=branch=opp=rep=zero
    if cfg["state_target"]:
        status=2*good.long()+raw_ok.long()
        ce=source.state_loss(logp,status,active,dict(conditional=True,balanced=True))
        loss=loss+.018*ce
    if cfg["value_target"]:
        effect=(active[:,None,None]*F.smooth_l1_loss(
            values,target,beta=.1,reduction="none")).mean()
        loss=loss+.08*effect
    if cfg["rank_opposite"]:
        order,harm,opp,rep=peer_losses(values,target,active)
        loss=loss+.012*order
        if cfg["repeat_harm"]:
            loss=loss+.04*harm
    if cfg["simulator_targets"]:
        sim=F.smooth_l1_loss(prediction,local,beta=.1)
        loss=loss+.08*sim
    if cfg["branch_protection"]:
        delta=prior.changed_margins(reader,h,base_feat,candidate,labels)-baseline[:,None]
        joint=h+(candidate-base_feat).sum(1)
        omitted=prior.changed_margins(reader,joint,candidate,base_feat,labels)
        risk=torch.maximum(-delta,omitted-now[:,None]).amax(1)
        branch=(weight*(good&~raw_ok)*F.relu(risk-.015)).mean()
        loss=loss+.20*branch
    hit=z.argmax(1)==labels
    values=torch.stack((loss,wave,identity,preserve,center,imbalance,ce,effect,order,harm,
                        sim,branch,opp,rep,(hit&~good).float().mean(),(~hit&good).float().mean(),
                        size,*w.mean(0))).detach()
    return loss,values


def freeze_bank(model):
    model.bank.requires_grad_(False).eval().zero_grad(set_to_none=True)
    for head in model.heads:
        head.copy_from(model.bank)
    model.heads.train()
    opts=[]
    for head in model.heads[4:]:
        groups=[dict(params=head.policy.parameters())]
        for sub in (head.physical,head.detail):
            if sub is not None:
                groups.append(dict(params=sub.parameters(),lr=.00012))
        opts.append(optimizer(groups))
    return opts


def train_controls(model,opts,reader,project,side,data):
    a=data[1]
    state=prior.prepare(model,reader,project,side,data)
    with torch.no_grad():
        shared=model.bank(a,*state[:2])
        target=action_targets(reader,project,side,a,shared,state)
        local=tile_targets(data)
    records=[]
    for head,opt in zip(model.heads[4:],opts,strict=True):
        loss,row=policy_loss(head,reader,project,side,a,state,shared,target,local)
        grad=step(loss,head,opt)
        records.append(torch.cat((row,grad.view(1))))
    return torch.stack(records)


def split_ids(selected):
    ids=[np.concatenate([pieces(selected[j])[4] for j in range(start,8,2)]) for start in (0,1)]
    if any(len(t)!=600 for t in ids) or len(np.unique(np.concatenate(ids)))!=1200:
        raise ValueError("Stage partition mismatch")
    return ids


def redraw(model,data,generator):
    draws=previous.extra_draws(model,data,generator)
    return tuple(torch.cat((t,v[72:])) for t,v in zip(draws,data,strict=True))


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
    model.bank.train()
    banklog=[]
    history=[]
    used=[]
    for phase in (0,1):
        opts=freeze_bank(model) if phase else [optimizer(model.bank.parameters())]
        schedulers=[torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.000025) for opt in opts]
        for epoch in range(2):
            for j in (2*torch.randperm(4,generator=gen)+phase).tolist():
                q=cache(side,j,selected[j])[4]
                if not epoch:
                    used.append(q["ids"])
                total=torch.zeros((16,len(FIELDS)) if phase else (len(BANK_FIELDS),),device="cuda")
                for slot,single in batches(gen):
                    data=items(q,0,slot,single)
                    if epoch:
                        data=redraw(model,data,rng)
                    if phase:
                        row=train_controls(model,opts,reader,project,side,data)
                    else:
                        row=train_bank(model,opts[0],reader,project,side,data)
                    total+=row
                    if not banklog and not phase and schedulers[0].last_epoch in (0,9):
                        print("FIT",side,key,schedulers[0].last_epoch+1,row[0].item(),
                              round(time.monotonic()-start,2),flush=True)
                    for scheduler in schedulers:
                        scheduler.step()
                if not total.isfinite().all():
                    raise FloatingPointError("Nonfinite training statistics")
                log=history if phase else banklog
                log.append((total/75).tolist())
                print("FIT",side,key,phase*600+len(log)*75,float(total[...,0].mean()/75),
                      round(time.monotonic()-start,2),flush=True)
        if any(t.last_epoch!=600 for t in schedulers):
            raise ValueError("Stage update mismatch")
        if not phase:
            bank_seconds=time.monotonic()-start
    reader.close()
    guard.end_reader(ref)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    for i,k in enumerate(group(key)):
        ctrl=i>=4
        ids=torch.cat(used if ctrl else used[:4])
        count=1200 if ctrl else 600
        scenes=torch.bincount(ids[:,3])
        if (ids[:,0].unique().numel()!=count or
                scenes.tolist()!=[v*count for v in (2,2,4,2,2,6)]):
            raise ValueError("Source coverage mismatch")
        counts=dict(U=dict(packets=count,unique=count*72,noise_pairs=count*36,clean=count*2,
                           corrupt=count*72,scenes=(4*scenes).tolist()),
                    receiver_slots=torch.bincount(ids[:,1]).tolist())
        params=parameter_counts(model,model.heads[i])
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),bank_history=banklog,bank_fields=BANK_FIELDS,
               history=[r[i-4] for r in history] if ctrl else [],fields=FIELDS,
               params=params["g_params"],trainable=params["g_trainable"],pack_params=params["pack_params"],
               seconds=seconds if ctrl else bank_seconds,group_seconds=seconds,peak_MiB=peak))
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
    split_ids(ids_for(side))
    bankopt=optimizer(model.bank.parameters())
    first_row=train_bank(model,bankopt,reader,project,side,data)
    opts=freeze_bank(model)
    other=cache(side,1,ids_for(side)[1])[4]
    refresh=redraw(model,items(other,0,slot,single),
                   torch.Generator(device="cuda").manual_seed(SEED+11))
    fitlog=train_controls(model,opts,reader,project,side,refresh)
    if (not first_row.isfinite().all() or not first_row[-1]>0 or not fitlog.isfinite().all()
            or not (fitlog[:,-1]>0).all() or first_row.numel()!=len(BANK_FIELDS)
            or fitlog.shape!=(16,len(FIELDS))
            or any(p.grad is not None for p in [*model.parent.parameters(),*model.field.parameters(),
                                               *model.bank.parameters()])):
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
