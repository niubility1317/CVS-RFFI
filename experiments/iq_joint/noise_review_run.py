"""Source-only repeated noise calibration and independent post-selection training."""
import sys,time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin_run as old
import conditional_residual_run as prior
import path_contrast_run as prev
from path_contrast_run import calibration_ids,logistic_fit,calibration_allocation,pool
from event_replay_run import replay_plan,noise_order
from action_control_run import optimizer,step,split_ids
from counter_filter_run import tile_targets
from window_action import rms
import noise_review as m
from noise_review import ARMS,Recovery,choose,first,group,origin,N,config
from direct_paired_run import cache,ids_for,pieces,earlier,allocation,fixed
from complex_wave_run import batches
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261221-phase1-iq-noise-review-wisig-lora-m320-r162"
SEED=2026125401
VERIFY_SEED=2026125451
FIELDS=("loss","activity","direction","margin","opposite","simulator","impact","fix","harm","gradient")
evaluate=partial(old.risk.evaluate,selector=m.select,actions=m.ACTIONS,absolute=True)
stats=partial(old.risk.stats,actions=m.ACTIONS)


def metadata(side,key):
    src=prev.metadata(side,origin(key))
    cfg=config(key)
    steps=150*cfg["draws"]
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                source_field=src["source_field"],source_prior=src["source_prior"],source_policy=origin(key),
                sources=src["sources"]+[(b.RUNS/prev.RUN/side/origin(key)/"final.pt").as_posix()],
                bank=src["bank"],physical_source=src["physical_source"],draw_seed=src["draw_seed"],
                parent="PDV4",reader_seed=src["reader_seed"],seed=SEED,steps=steps,updates=steps,
                batch=98 if cfg["verifier"] else 0,calibration_seed=prev.CAL_SEED,calibration_packets=600,
                verification_seed=VERIFY_SEED,extra_noise_seed=SEED+11,calibration_noise_seed=SEED+21,
                packets=600 if cfg["verifier"] else 0,paired=True,choices=m.ACTIONS,
                inherited_steps=2400,U_label_reads=0,target_reads=0,
                labelled_identity_updates=0,f_updated=False,**cfg)


def parameter_counts(model,head):
    def size(block):
        return sum(p.numel() for p in block.parameters())
    fixed=sum(size(t) for t in (model.parent,model.field,model.bank,model.anchor,model.predictor))
    return dict(g_params=fixed+size(head),g_trainable=size(head),pack_params=size(model),
                bank_parameters=size(model.bank),prior_parameters=size(model.anchor),
                policy_parameters=size(model.predictor),control_parameters=size(head))


def assemble(side,key):
    lead=origin(key)
    path=b.RUNS/prev.RUN/side/lead
    actual=b.read(path/"frozen.json")
    if (actual["calibration"] is not None or actual["source_index"]!=10 or
            any(actual.get(k)!=v for k,v in prev.metadata(side,lead).items())):
        raise ValueError("Expected the matching uncalibrated K policy")
    source=load(path/"final.pt",prev.Recovery(lead,b.N[side]))
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],source)


def verification_allocation(groups,mates,nl):
    used=np.r_[allocation(groups,mates,nl).ravel(),fixed.partners(groups,mates,nl).ravel(),
               calibration_allocation(groups,mates,nl).ravel()]
    free=(np.arange(len(mates))<mates)&(np.arange(len(mates))>=nl)
    free[used]=False
    free[mates[used]]=False
    rng=np.random.default_rng(VERIFY_SEED)
    pick=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),120,replace=False)
                   for g in np.unique(groups)])
    if (pick.shape!=(5,120) or len(np.unique(pick))!=600 or np.any(pick<nl)
            or np.intersect1d(pick,np.r_[used,mates[used]]).size
            or np.intersect1d(pick,mates[pick]).size):
        raise ValueError("Verifier role or physical overlap")
    return pick[None]


def verification_ids(side):
    src=b.source_parent(side)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    return verification_allocation(pool.load_order(side,src,mates,nl)[0],mates,nl)[0]


@torch.no_grad()
def source_table(side,verify):
    sampler=verification_allocation if verify else calibration_allocation
    slots=18 if verify else 12
    seed=VERIFY_SEED if verify else prev.CAL_SEED
    clean=[]
    material=[[] for _ in range(slots)]
    for x,y,s,info,_ in pool.source_batches(side,0,sampler=sampler,draw=seed):
        code=int(info[0,2])
        if code<slots:
            material[code].append((y.cpu(),s.cpu(),info.cpu()))
        elif code==24:
            clean.append((x.cpu(),info[:,0].cpu()))
    x,ids=(torch.cat(v) for v in zip(*clean,strict=True))
    by_slot=[[torch.cat(v) for v in zip(*rows,strict=True)] for rows in material]
    y,s,info=(torch.stack(v,1) for v in zip(*by_slot,strict=True))
    expected=(verification_ids if verify else calibration_ids)(side)
    frequencies=[2,2,4,2,2,6] if verify else [2]*6
    if (not torch.equal(ids,torch.tensor(expected.ravel().tolist(),dtype=ids.dtype))
            or not torch.equal(info[:,:,0],ids[:,None].expand(-1,slots))
            or not (F.one_hot(info[:,:,3].long(),6).sum(1)==torch.tensor(frequencies)).all()):
        raise ValueError("Physical packet, channel or scene mismatch")
    return x,y.flatten(0,1),s.flatten(0,1),info.flatten(0,1)


def noise_draws(s,y,eps):
    # The two draws use the same complex direction. One fixes realized RMS.
    scale=rms(y-s)
    return s+scale*eps/rms(eps),s+scale*eps


def family_fit(signal,hit):
    models=[]
    for start in (0,4):
        values=signal[:,start:start+4].reshape(-1,1,2)
        anchor=hit[:,:1].expand(-1,4)
        act=hit[:,start+1:start+5]
        results=torch.stack((anchor,act),-1).reshape(-1,2)
        models.append(logistic_fit(values,results).expand(-1,4,-1))
    return torch.cat(models,1)


def fit_calibration(model,observed):
    # Original, equal-power redraw, matched-direction Gaussian, independent Gaussian, clean.
    designs=((1,),(2,),(0,1),(0,2),(0,1,2,3),(0,1,2,3),(0,),(3,))
    stats=[]
    for idx,d in enumerate(designs):
        signals,hit=[torch.cat([observed[t][i] for t in (*d,4)]) for i in (0,1)]
        family=idx==5
        coeff=(family_fit if family else logistic_fit)(signals,hit)
        model.coefficients[idx].copy_(coeff)
        change=hit[:,1:]!=hit[:,:1]
        if idx==4:
            # Independent channel locations with at least one measured change.
            flips=torch.stack([v[1][:,1:]!=v[1][:,:1] for v in observed[:4]])
            model.support.copy_(flips.any(0).sum(0))
        stats.append(dict(slot=idx,draws=list(d),n=len(hit),family=family,
                          rescue=(change&hit[:,1:]).sum(0).tolist(),
                          harm=(change&~hit[:,1:]).sum(0).tolist(),coefficients=coeff.tolist()))
    return dict(stats=stats,support=model.support.tolist())


@torch.no_grad()
def calibrate(side,model,reader,project,smoke=False):
    x,y,s,_=source_table(side,False)
    rng=torch.Generator().manual_seed(SEED+21)
    table=[[] for _ in range(5)]
    for start in range(0,60 if smoke else len(y),60):
        sl=slice(start,start+60)
        j=s[sl]
        ref=x[start//12:start//12+5].cuda()
        labels=prior.readout(reader,project,side,ref)[0].argmax(1)
        eps=torch.randn(j.shape,dtype=j.dtype,generator=rng)
        eq,normal=noise_draws(j,y[sl],eps)
        more=noise_draws(j,y[sl],torch.randn(j.shape,dtype=j.dtype,generator=rng))[1]
        for i,current in enumerate((y[sl],eq,normal,more,ref)):
            iq=current.cuda()
            lab=labels if i==4 else labels.repeat_interleave(12)
            waves,features=model.base(iq,model.parent(iq))
            signals=model.predictor.signals(features)[1]
            z=prior.readout(reader,project,side,waves.flatten(0,1))[0]
            hit=z.argmax(1).reshape(len(iq),m.ACTIONS)==lab[:,None]
            table[i].append((signals.cpu(),hit.cpu()))
    observed=[tuple(torch.cat(t) for t in zip(*blocks,strict=True)) for blocks in table]
    if [len(t[0]) for t in observed]!=([60]*4+[5] if smoke else [7200]*4+[600]):
        raise ValueError("Calibration draw mismatch")
    return fit_calibration(model,observed)


@torch.no_grad()
def verifier_batch(model,reader,project,source,epoch,slot,single,rng):
    x,obs,s,ids=source
    z=s[slot]
    eps=torch.randn(z.shape,dtype=z.dtype,generator=rng)
    equal,gaussian=noise_draws(z,obs[slot],eps)
    if not epoch:
        pair=(obs[slot],equal)
    else:
        other=torch.randn(z.shape,dtype=z.dtype,generator=rng)
        pair=(gaussian,noise_draws(z,obs[slot],other)[1])
    clean=x[single]
    y=torch.cat((*pair,clean)).cuda()
    signal=torch.cat((z,z,clean)).cuda()
    original=torch.cat((x[slot//18],x[slot//18],clean)).cuda()
    a=model.parent(y)
    quiet=model.parent(signal)
    scores,features,hit,level,prob,impact,noise=prev.measure(model,reader,project,(y,a,signal,quiet,original))
    return (*features,hit,level,prob,impact,noise,scores[:,6]),ids[slot,:4],y


def loss_for(head,data):
    info,context,desc,hit,level,prob,impact,noise,proposal=data
    cfg=head.cfg
    logits,pred,branch=head.predict((info,context,desc))
    activity,direction=logits.unbind(2)
    selected=F.one_hot(proposal.argmax(1),m.ACTIONS-1).float()
    mask=selected if cfg["winner_only"] else .5*selected+.5/(m.ACTIONS-1)
    weight=mask*(.25+.75*prob[:,None])
    flip=hit[:,1:]!=hit[:,:1]
    # Positive weight and logit offset use the same factor, preserving probability scale.
    active=activity+3.4657359027997265
    act=(weight*(32.*flip.float()*F.softplus(-active)+(~flip).float()*F.softplus(active))).sum()/len(hit)
    sign=F.binary_cross_entropy_with_logits(direction,hit[:,1:].float(),reduction="none")
    direction_loss=(weight*flip*sign).sum()/((mask*flip).sum()+1.)
    change=hit[:,1:].float()-hit[:,:1].float()
    gain=.7*((level[:,1:]-level[:,:1])/.12).tanh()+.3*change
    estimate=direction.tanh()
    margin_loss=(weight*F.smooth_l1_loss(estimate,gain,reduction="none",beta=.1)).sum()/len(hit)
    pair=sim=feature=estimate.new_zeros(())
    if cfg["noise_target"]:
        pair=noise_order(estimate,gain,prob)
        sim=F.smooth_l1_loss(pred,noise,beta=.1)
    if cfg["impact"]:
        feature=F.smooth_l1_loss(branch.tanh(),impact[:,1:],beta=.1)
    loss=.06*act+.10*direction_loss+.05*margin_loss+.02*pair+.08*sim+.12*feature
    with torch.no_grad():
        score=m.veto(proposal,logits.sigmoid(),1,0.)
        chosen=F.pad(score,(1,0)).argmax(1)
        result=hit.gather(1,chosen[:,None]).flatten()
        fix=(result&~hit[:,0]).float().mean()
        harm=(~result&hit[:,0]).float().mean()
    return loss,torch.stack((loss,act,direction_loss,margin_loss,pair,sim,feature,fix,harm)).detach()


def update(head,opt,data):
    loss,row=loss_for(head,data)
    grad=step(loss,head,opt)
    return torch.cat((row,grad.view(1)))


def copy_heads(model):
    for i in range(17,N):
        model.heads[i].load_state_dict(model.heads[m.BASE[i]].state_dict(),strict=True)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key).eval().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    profile=calibrate(side,model,reader,project)
    cal_seconds=time.monotonic()-start
    print("CALIBRATED",side,key,round(cal_seconds,2),flush=True)
    source=source_table(side,True)
    rng=torch.Generator().manual_seed(SEED+11)
    gen=torch.Generator().manual_seed(SEED+3)
    bank=[]
    packet=[]
    for epoch in range(4):
        order=torch.randperm(10800,generator=gen).view(300,36)
        controls=torch.randperm(600,generator=gen).view(300,2)
        for slot,single in zip(order,controls,strict=True):
            data,ids,_=verifier_batch(model,reader,project,source,epoch,slot,single,rng)
            bank.append(tuple(t.cpu() for t in data))
            packet.append(ids)
            if len(bank) in (1,10) or len(bank)%75==0:
                print("MEASURE",side,key,len(bank),round(time.monotonic()-start,2),flush=True)
    reader.close()
    guard.end_reader(ref)
    measure_seconds=time.monotonic()-start
    ids=torch.stack(packet)
    table=tuple(torch.cat(t) for t in zip(*bank,strict=True))
    del bank,source
    if not all(t.isfinite().all() for t in table):
        raise FloatingPointError("Nonfinite verifier observations")
    exposure={}
    schedules={}
    for start_step in (0,600):
        end=start_step+600
        plans,summary=replay_plan(table[3][start_step*74:end*74],ids[start_step:end],SEED+end)
        schedules[start_step]={mode:(p+start_step*74).cuda() for mode,p in plans.items()}
        exposure[start_step]=summary
    table=tuple(t.cuda() for t in table)
    opts={}
    schedulers={}
    for i in m.TRAIN:
        head=model.heads[i].train()
        opts[i]=optimizer(head.parameters())
        schedulers[i]=torch.optim.lr_scheduler.CosineAnnealingLR(opts[i],head.cfg["draws"]*150,
                                                                 eta_min=.000025)
    history=[[] for _ in model.heads]
    for start_step in (0,600):
        active=m.TRAIN if not start_step else (16,)
        for chunk in range(8):
            total=torch.zeros((len(active),len(FIELDS)),device="cuda")
            for ix in range(chunk*75,(chunk+1)*75):
                batch={}
                for offset,i in enumerate(active):
                    head=model.heads[i]
                    mode=head.cfg["replay"]
                    if mode not in batch:
                        loc=schedules[start_step][mode][ix]
                        batch[mode]=tuple(t.index_select(0,loc) for t in table)
                    total[offset]+=update(head,opts[i],batch[mode])
                    schedulers[i].step()
            if not total.isfinite().all():
                raise FloatingPointError("Nonfinite verifier updates")
            for i,row in zip(active,(total/75).tolist(),strict=True):
                history[i].append(row)
            print("FIT",side,key,len(history[16])*75,float(total[:,0].mean()/75),
                  round(time.monotonic()-start,2),flush=True)
        if not start_step:
            short_seconds=time.monotonic()-start
    copy_heads(model)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    original=ids[:300].reshape(-1,4)
    scenes=torch.bincount(original[:,3])
    if (original[:,0].unique().numel()!=600 or scenes.tolist()!=[v*600 for v in (2,2,4,2,2,6)]):
        raise ValueError("Verifier coverage mismatch")
    for i,k in enumerate(group(key)):
        cfg=config(k)
        draws=cfg["draws"]
        j=cfg["source_index"]
        if ((draws and schedulers[j].last_epoch!=draws*150) or len(history[j])!=draws*2):
            raise ValueError("Verifier update mismatch")
        audit=[exposure[t][cfg["replay"]] for t in range(0,150*draws,600)]
        counts=dict(U=dict(packets=600 if draws else 0,unique=600*18*draws,noise_pairs=600*9*draws,
                           clean=600*draws//2,corrupt=600*18*draws,scenes=(draws*scenes).tolist()),
                    receiver_slots=torch.bincount(original[:,1]).tolist() if draws else [0]*5)
        params=parameter_counts(model,model.heads[i])
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history[j],fields=FIELDS,
               params=params["g_params"],trainable=params["g_trainable"],pack_params=params["pack_params"],
               exposure=audit,measure_seconds=measure_seconds,calibration=profile,calibration_seconds=cal_seconds,
               seconds=cal_seconds if not draws else short_seconds if draws==4 else seconds,
               group_seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def smoke(side):
    key=ARMS[-N]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    profile=calibrate(side,model,reader,project,smoke=True)
    source=source_table(side,True)
    if len(profile["stats"])!=8 or len(source[1])!=10800:
        raise ValueError("Incomplete source partitions")
    print("SOURCE_PARTITIONS_PASS",side,600,600,flush=True)
    slot,single=next(batches(torch.Generator().manual_seed(SEED)))
    data,_,obs=verifier_batch(model,reader,project,source,1,slot,single,
                              torch.Generator().manual_seed(SEED+11))
    idx=torch.cat((torch.arange(36),torch.arange(12),torch.arange(36,72),
                   torch.arange(36,48),torch.arange(72,74))).cuda()
    larger=tuple(t.index_select(0,idx) for t in data)
    fitlog=torch.stack([update(model.heads[i],optimizer(model.heads[i].parameters()),larger)
                        for i in m.TRAIN])
    copy_heads(model)
    if (not fitlog.isfinite().all() or not (fitlog[:,-1]>0).all()
            or fitlog.shape!=(len(m.TRAIN),len(FIELDS))
            or any(p.grad is not None or p.requires_grad for block in
                   (model.parent,model.field,model.bank,model.anchor,model.predictor) for p in block.parameters())):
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
