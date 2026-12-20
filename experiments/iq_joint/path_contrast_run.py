"""Cross-packet path learning with disjoint source calibration."""
import sys,time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin_run as old
import conditional_residual_run as prior
from counter_filter_run import tile_targets
import action_control_run as prev
from action_control_run import optimizer,step,split_ids,redraw
from event_replay_run import replay_plan as old_replay,pair_loss,noise_order
from direct_paired_run import allocation,pool,fixed
import path_contrast as m
from path_contrast import ARMS,Recovery,choose,first,group,origin,N,config
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import batches
from fingerprint_preserve import FrozenReadout,margin,relation,TIME,FREQ,PA,RESPONSE,JOINT
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261221-phase1-iq-path-contrast-fix-wisig-lora-m320-r161"
SEED=2026125201
CAL_SEED=2026125251
FIELDS=("loss","fit","ranking","within","pairs","opposite","simulator","impact","activity",
        "direction","fix","damage","changed","gradient")
evaluate=partial(old.risk.evaluate,selector=m.select,actions=m.ACTIONS,absolute=True)
stats=partial(old.risk.stats,actions=m.ACTIONS)


def metadata(side,key):
    src=prev.metadata(side,origin(key))
    steps=150*config(key)["draws"]
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                source_field=src["source_field"],source_prior=origin(key),
                sources=src["sources"]+[(b.RUNS/prev.RUN/side/origin(key)/"final.pt").as_posix()],
                bank=src["bank"],physical_source=src["physical_source"],draw_seed=src["draw_seed"],
                parent="PDV4",reader_seed=src["reader_seed"],seed=SEED,steps=steps,updates=steps,
                batch=98,calibration_seed=CAL_SEED,calibration_packets=600 if config(key)["calibrated"] else 0,
                extra_noise_seed=SEED+11,packets=600,paired=True,choices=m.ACTIONS,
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


def calibration_allocation(groups,mates,nl):
    """A separate 120 natural packets per source receiver, excluding both ends of old pairs."""
    used=np.r_[allocation(groups,mates,nl).ravel(),fixed.partners(groups,mates,nl).ravel()]
    free=(np.arange(len(mates))<mates)&(np.arange(len(mates))>=nl)
    free[used]=False
    free[mates[used]]=False
    rng=np.random.default_rng(CAL_SEED)
    pick=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),120,replace=False)
                   for g in np.unique(groups)])
    if (pick.shape!=(5,120) or len(np.unique(pick))!=600 or np.any(pick<nl)
            or np.intersect1d(pick,np.r_[used,mates[used]]).size
            or np.intersect1d(pick,mates[pick]).size):
        raise ValueError("Calibration role or physical overlap")
    return pick[None]


def calibration_ids(side):
    src=b.source_parent(side)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    return calibration_allocation(pool.load_order(side,src,mates,nl)[0],mates,nl)[0]


@torch.no_grad()
def calibration_table(side,model,reader,project):
    xs=[]
    ys=[]
    selected=[]
    for x,y,_,info,_ in pool.source_batches(side,0,sampler=calibration_allocation,draw=CAL_SEED):
        if int(info[0,2])<12 or int(info[0,2])==24:
            xs.append(x.cpu())
            ys.append(y.cpu())
            selected.append(info.cpu())
    ids=torch.cat(selected)
    clean=ids[:,2]==24
    expected=torch.tensor(calibration_ids(side).ravel().tolist(),dtype=ids.dtype)
    if (not torch.equal(ids[clean,0],expected)
            or torch.bincount(ids[~clean,3]).tolist()!=[1200]*6
            or not (ids[:,0].unique(return_counts=True)[1]==13).all()):
        raise ValueError("Broken natural calibration cohort")
    pieces=[]
    for x,y in zip(torch.cat(xs).split(60),torch.cat(ys).split(60),strict=True):
        x,y=x.cuda(),y.cuda()
        waves,obs=model.observe(y,model.parent(y))
        lab=prior.readout(reader,project,side,x)[0].argmax(1)
        pred=prior.readout(reader,project,side,waves.flatten(0,1))[0].argmax(1)
        hit=pred.reshape(len(x),m.ACTIONS)==lab[:,None]
        pieces.append(tuple(t.cpu() for t in (*obs,hit)))
    return tuple(torch.cat(t) for t in zip(*pieces,strict=True))


def logistic_fit(signals,hit):
    """Two regularized one-dimensional logistic fits per action, using natural frequencies."""
    changed=(hit[:,1:]!=hit[:,:1])
    target=torch.stack((changed,hit[:,1:]),-1).double()
    mask=torch.stack((torch.ones_like(changed),changed),-1).double()
    x=signals.double()
    n=mask.sum(0)
    mu=(mask*x).sum(0)/n.clamp_min(1.)
    sigma=((x-mu).square()*mask).sum(0)/n.clamp_min(1.)
    sigma=sigma.sqrt().clamp_min(1.e-4)
    x=(x-mu)/sigma
    # Pseudo-counts at the feature center regularize very rare changes.
    mass=x.new_tensor([2.,12.])
    expected=((target*mask).sum(0)+.5*mass)/(n+mass)
    intercept=torch.logit(expected)
    slope=torch.zeros_like(intercept)
    for _ in range(15):
        q=(intercept+x*slope).sigmoid()
        p0=intercept.sigmoid()
        resid=(q-target)*mask
        w=q*(1.-q)*mask
        b0=resid.sum(0)+mass*(p0-.5)
        b1=(resid*x).sum(0)+6.*slope
        h00=w.sum(0)+mass*p0*(1.-p0)
        h01=(w*x).sum(0)
        h11=(w*x.square()).sum(0)+6.
        den=(h00*h11-h01.square()).clamp_min(1.e-12)
        intercept-=((h11*b0-h01*b1)/den).clamp(-1.,1.)
        slope-=((h00*b1-h01*b0)/den).clamp(-1.,1.)
    params=torch.stack((mu,sigma,slope,intercept)).float()
    if not params.isfinite().all():
        raise FloatingPointError("Nonfinite calibration")
    return params


@torch.no_grad()
def calibrate(model,table):
    model.eval()
    cache={}
    stats={}
    for i in range(m.FIT,m.N):
        head=model.heads[i]
        j=head.cfg["source_index"]
        src=model.heads[j]
        head.load_state_dict(src.state_dict(),strict=True)
        if j not in cache:
            evidence=[]
            for batch in zip(*[t.split(128) for t in table[:3]],strict=True):
                evidence.append(src.signals(tuple(t.cuda() for t in batch))[1].cpu())
            sig=torch.cat(evidence)
            cache[j]=logistic_fit(sig,table[3])
        head.calibration.copy_(cache[j])
        if any(not torch.equal(p,q) for p,q in zip(head.parameters(),src.parameters(),strict=True)):
            raise ValueError("Calibration changed neural weights")
        hit=table[3]
        stats[i]=dict(n=len(hit),rescue=(~hit[:,:1]&hit[:,1:]).sum(0).tolist(),
                      harm=(hit[:,:1]&~hit[:,1:]).sum(0).tolist(),coefficients=cache[j].tolist())
    return stats


@torch.no_grad()
def measure(model,reader,project,data):
    y,a,_,_,x=data
    waves,obs=model.observe(y,a)
    clean=prior.readout(reader,project,reader.side,x)[0]
    prob,labels=clean.softmax(1).max(1)
    z,h,feat=prior.readout(reader,project,reader.side,waves.flatten(0,1))
    lab=labels.repeat_interleave(m.ACTIONS)
    hit=(z.argmax(1)==lab).view(len(y),m.ACTIONS)
    level=margin(z,lab).view(len(y),m.ACTIONS)
    # Exchange one PAMF contribution at a time between the old H and the new wave.
    old_h=h[::m.ACTIONS].repeat_interleave(m.ACTIONS,0)
    old_feat=feat[::m.ACTIONS].repeat_interleave(m.ACTIONS,0)
    added=prior.changed_margins(reader,old_h,old_feat,feat,lab).view(len(y),m.ACTIONS,4)
    removed=prior.changed_margins(reader,h,feat,old_feat,lab).view(len(y),m.ACTIONS,4)
    effect=(added-level[:,:1,None]+level[:,:,None]-removed)/.24
    return (*obs,hit,level,prob,effect.tanh(),tile_targets(data))


def replay_plan(hit,ids,seed):
    plans,info=old_replay(hit,ids,seed)
    steps=len(ids)
    rng=torch.Generator().manual_seed(seed+91)
    slots=74*torch.arange(steps)[:,None]+torch.arange(36)
    positions=slots.flatten()
    packet=ids[:,:,0].flatten()
    scene=ids[:,:,3].flatten()
    twin=torch.stack((hit[positions],hit[positions+36]),1)
    rescue=~twin[:,:,:1]&twin[:,:,1:]
    damage=twin[:,:,:1]&~twin[:,:,1:]
    event_pos=plans["event"][:,36:48]
    ticket=event_pos//74*36+event_pos%74
    strata=scene[ticket]
    matched=torch.empty_like(ticket)
    pools=[]
    def sample(which,num):
        _,index,counts=torch.unique(packet[which],return_inverse=True,return_counts=True)
        return which[torch.multinomial(counts[index].double().reciprocal(),num,
                                       replacement=True,generator=rng)]
    for j in range(6):
        ix=strata==j
        valid=scene==j
        options=valid.nonzero().flatten()
        if ix.any():
            matched[ix]=options[torch.randint(len(options),(int(ix.sum()),),generator=rng)]
        for action in range(m.ACTIONS-1):
            a=(valid&rescue[:,:,action].any(1)).nonzero().flatten()
            d=(valid&damage[:,:,action].any(1)).nonzero().flatten()
            if len(a) and len(d):
                pools.append((a,d))
    if not pools:
        raise ValueError("No action and scene have both rescue and damage events")
    selection=torch.randint(len(pools),(steps,6),generator=rng)
    positive,negative=torch.empty_like(selection),torch.empty_like(selection)
    for j,(a,d) in enumerate(pools):
        ix=selection==j
        if ix.any():
            size=int(ix.sum())
            positive[ix]=sample(a,size)
            negative[ix]=sample(d,size)
    for mode,choice in (("scene",matched),("targeted",torch.cat((positive,negative),1))):
        t=choice.flatten()
        info[mode]=dict(info["event"],extra_unique=int(t.unique().numel()),
                        extra_packets=int(packet[t].unique().numel()),
                        extra_rescue=int(rescue[t].any(2).sum()),extra_harm=int(damage[t].any(2).sum()),
                        extra_all_correct=int(twin[t].all(2).sum()),
                        extra_all_wrong=int((~twin[t]).all(2).sum()),
                        extra_scenes=(2*torch.bincount(scene[t],minlength=6)).tolist())
        picked=torch.cat((slots,positions[choice]),1)
        plans[mode]=torch.cat((picked,picked+36,slots[:,:2]+72),1)
    if info["scene"]["extra_scenes"]!=info["event"]["extra_scenes"]:
        raise ValueError("Mismatched scene control")
    for report in info.values():
        report["strata"]=len(pools)
    return plans,info


def within_loss(score,hit,packet,scene,matched):
    fix=~hit[:,:1]&hit[:,1:]
    harm=hit[:,:1]&~hit[:,1:]
    mask=fix[:,None]&harm[None,:]
    mask&=(packet[:,None]!=packet[None,:])[:,:,None]
    if matched:
        mask&=(scene[:,None]==scene[None,:])[:,:,None]
    gap=score[:,None,1:]-score[None,:,1:]
    count=mask.sum((0,1))
    per=(F.softplus(-gap/.10)*mask).sum((0,1))/(count+1.)
    return per.sum()/(count>0).sum().clamp_min(1),count.sum().float()


def transition_loss(evidence,hit,weight):
    flip,sign=evidence.unbind(-1)
    diff=hit[:,1:]!=hit[:,:1]
    positive=hit[:,1:].float()
    activity=(weight[:,None]*F.binary_cross_entropy_with_logits(flip,diff.float(),reduction="none")).mean()
    direction=F.binary_cross_entropy_with_logits(sign,positive,reduction="none")
    # Equalize directions within each action when both are available.
    cases=torch.stack((diff&hit[:,1:],diff&~hit[:,1:]),-1)
    count=cases.sum(0)
    cost=(direction[:,:,None]*weight[:,None,None]*cases).sum(0)/(count+1.)
    return activity,cost.sum()/(count>0).sum().clamp_min(1)


def loss_for(head,data):
    context,local,features,hit,level,trust,effect,noise,packet,scene=data
    cfg=head.cfg
    score,evidence,aux,pred=head.signals((context,local,features))
    gain=.7*((level-level[:,:1])/.12).tanh()+.3*(hit.float()-hit[:,:1].float())
    weight=.25+.75*trust
    within=count=opposite=sim=feature=active=sign=score.new_zeros(())
    rank,fit=pair_loss(score,hit,level,weight)
    if cfg["across"]:
        within,count=within_loss(score[:-2],hit[:-2],packet[:-2],scene[:-2],cfg["matched"])
    if cfg["noise_order"]:
        opposite=noise_order(score,gain,weight)
        sim=F.smooth_l1_loss(pred,noise,beta=.1)
    if cfg["impact"]:
        feature=F.smooth_l1_loss((aux-aux[:,:1]).tanh(),effect,beta=.1)
    if cfg["transition"]:
        active,sign=transition_loss(evidence,hit,weight)
    loss=(.15*fit+.035*rank+.04*within+.015*opposite+.08*sim+.12*feature+
          .04*active+.06*sign)
    with torch.no_grad():
        choice=m.select_index(score,cfg)
        picked=hit.gather(1,choice[:,None]).flatten()
        fix=(picked&~hit[:,0]).float().mean()
        damage=(~picked&hit[:,0]).float().mean()
        changed=(choice!=0).float().mean()
    return loss,torch.stack((loss,fit,rank,within,count,opposite,sim,feature,active,sign,
                             fix,damage,changed)).detach()


def update(head,opt,data):
    loss,row=loss_for(head,data)
    grad=step(loss,head,opt)
    return torch.cat((row,grad.view(1)))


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
    bank=[]
    packet=[]
    used=[]
    for epoch in range(4):
        for j in (2*torch.randperm(4,generator=gen)+1).tolist():
            q=cache(side,j,selected[j])[4]
            if not epoch:
                used.append(q["ids"])
            for slot,single in batches(gen):
                data=items(q,0,slot,single)
                if epoch:
                    data=redraw(model,data,rng)
                pack=measure(model,reader,project,data)
                bank.append(tuple(t.cpu() for t in pack))
                packet.append(q["ids"][slot,:4])
                if len(bank) in (1,10) or len(bank)%75==0:
                    print("MEASURE",side,key,len(bank),round(time.monotonic()-start,2),flush=True)
    calibration=calibration_table(side,model,reader,project)
    reader.close()
    guard.end_reader(ref)
    measure_seconds=time.monotonic()-start
    ids=torch.stack(packet)
    table=tuple(torch.cat(t) for t in zip(*bank,strict=True))
    del bank
    for column in (0,3):
        values=ids[:,:,column]
        control=torch.full((len(values),2),-1,dtype=values.dtype)
        table+= (torch.cat((values,values,control),1).flatten(),)
    if not all(t.isfinite().all() for t in table):
        raise FloatingPointError("Nonfinite source table")
    exposure={}
    schedules={}
    for steps in (600,1200):
        begin=steps-600
        plans,summary=replay_plan(table[3][begin*74:steps*74],ids[begin:steps],SEED+steps)
        schedules[begin]={mode:(p+begin*74).cuda() for mode,p in plans.items()}
        exposure[begin]=summary
    table=tuple(t.cuda() for t in table)
    trained=model.heads[:m.FIT]
    trained.train()
    opts=[optimizer(head.parameters()) for head in trained]
    schedulers=[torch.optim.lr_scheduler.CosineAnnealingLR(opt,150*head.cfg["draws"],eta_min=.000025)
                for opt,head in zip(opts,trained,strict=True)]
    history=[[] for _ in model.heads]
    for start_step in (0,600):
        offset=0 if start_step==0 else m.FIT-1
        for chunk in range(8):
            total=torch.zeros((m.FIT-offset,len(FIELDS)),device="cuda")
            for ix in range(chunk*75,(chunk+1)*75):
                batch={}
                for i in range(offset,m.FIT):
                    head=model.heads[i]
                    mode=head.cfg["replay"]
                    if mode not in batch:
                        loc=schedules[start_step][mode][ix]
                        batch[mode]=tuple(t.index_select(0,loc) for t in table)
                    total[i-offset]+=update(head,opts[i],batch[mode])
                    schedulers[i].step()
            if not total.isfinite().all():
                raise FloatingPointError("Nonfinite training statistics")
            for i,row in enumerate((total/75).tolist(),offset):
                history[i].append(row)
            print("FIT",side,key,len(history[-1])*75,float(total[:,0].mean()/75),
                  round(time.monotonic()-start,2),flush=True)
        if not start_step:
            short_seconds=time.monotonic()-start
    training_seconds=time.monotonic()-start
    profiles=calibrate(model,calibration)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    ids=torch.cat(used)
    scenes=torch.bincount(ids[:,3])
    if (ids[:,0].unique().numel()!=600 or scenes.tolist()!=[v*600 for v in (2,2,4,2,2,6)]):
        raise ValueError("Source coverage mismatch")
    for i,k in enumerate(group(key)):
        cfg=config(k)
        draws=cfg["draws"]
        j=cfg["source_index"]
        if schedulers[j].last_epoch!=draws*150 or len(history[j])!=draws*2:
            raise ValueError("Update mismatch")
        audit=[exposure[t][cfg["replay"]] for t in range(0,150*draws,600)]
        counts=dict(U=dict(packets=600,unique=600*18*draws,noise_pairs=600*9*draws,clean=600*draws//2,
                           corrupt=600*18*draws,scenes=(draws*scenes).tolist()),
                    receiver_slots=torch.bincount(ids[:,1]).tolist())
        params=parameter_counts(model,model.heads[i])
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history[j],fields=FIELDS,
               params=params["g_params"],trainable=params["g_trainable"],pack_params=params["pack_params"],
               exposure=audit,measure_seconds=measure_seconds,
               calibration=profiles.get(i),calibration_seconds=seconds-training_seconds,
               seconds=short_seconds if draws==4 else training_seconds,group_seconds=seconds,peak_MiB=peak))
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
    opts=[optimizer(head.parameters()) for head in model.heads[:m.FIT]]
    refresh=redraw(model,data,torch.Generator(device="cuda").manual_seed(SEED+11))
    obs=refresh[0]
    dataset=measure(model,reader,project,refresh)
    if dataset[2].shape!=(74,m.ACTIONS,16,19) or dataset[6].shape!=(74,m.ACTIONS,4):
        raise ValueError("Malformed IQ observations or branch measurements")
    for col in (0,3):
        values=q["ids"][slot,col]
        dataset+=(torch.cat((values,values,values[:2])).cuda(),)
    idx=torch.cat((torch.arange(36),torch.arange(12),torch.arange(36,72),
                   torch.arange(36,48),torch.arange(72,74))).cuda()
    larger=tuple(t.index_select(0,idx) for t in dataset)
    fitlog=torch.stack([update(head,opt,larger)
                        for head,opt in zip(model.heads[:m.FIT],opts,strict=True)])
    profiles=calibrate(model,calibration_table(side,model,reader,project))
    if len(profiles)!=9 or any(c["n"]!=7800 for c in profiles.values()):
        raise ValueError("Incomplete calibration readouts")
    print("FULL_CALIBRATION_PASS",side,len(profiles),7800,flush=True)
    if (not fitlog.isfinite().all() or not (fitlog[:,-1]>0).all()
            or fitlog.shape!=(m.FIT,len(FIELDS))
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
