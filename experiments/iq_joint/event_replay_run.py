"""Frozen source measurements and paired replay on an actual waveform grid."""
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
import event_replay as m
from event_replay import ARMS,Recovery,choose,first,group,origin,N,config
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import batches
from fingerprint_preserve import FrozenReadout,margin,relation,TIME,FREQ,PA,RESPONSE,JOINT
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261221-phase1-iq-event-replay-wisig-lora-m320-r160"
SEED=2026125001
FIELDS=("loss","fit","ranking","opposite","simulator","feature","fix","damage","changed","gradient")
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
                batch=74 if config(key)['replay']=='none' else 98,extra_noise_seed=SEED+11,packets=600,paired=True,choices=m.ACTIONS,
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


class Features(FrozenReadout):
    """Training-only early temporal relations, later relations, and five branch views."""
    def __init__(self,side,ref):
        super().__init__(side,ref)
        self.early=None
        self.handles.append(self.net.t1.register_forward_hook(self.capture))

    def capture(self,module,args,out):
        self.early=relation(out).reshape(-1,self.segments,8,8)

    def read(self,project,wave):
        groups=[]
        for w in wave.split(56 if self.side=="lora" else 256):
            z,_,feat,mid,_=self(project(w))
            if self.early is None or len(self.early)!=len(w):
                raise ValueError("Missing or mismatched temporal features")
            reps=[self.early.flatten(2),mid.flatten(2)]
            reps.extend(feat[:,:,k] for k in (TIME,FREQ,PA,RESPONSE,JOINT))
            groups.append((z,*[F.normalize(t,dim=-1,eps=1.e-6) for t in reps]))
            self.early=None
        return tuple(torch.cat(t) for t in zip(*groups,strict=True))


@torch.no_grad()
def measure(model,reader,project,data):
    y,a,_,_,x=data
    waves,obs=model.observe(y,a)
    clean,*goal=reader.read(project,x)
    prob,labels=clean.softmax(1).max(1)
    z,*views=reader.read(project,waves.flatten(0,1))
    lab=labels.repeat_interleave(m.ACTIONS)
    hit=(z.argmax(1)==lab).view(len(y),m.ACTIONS)
    level=margin(z,lab).view(len(y),m.ACTIONS)
    distances=[]
    for target,current in zip(goal,views,strict=True):
        # Retain segment correspondence for LoRa, average only after matching.
        match=(current.view(len(y),m.ACTIONS,*target.shape[1:])*target[:,None]).sum(-1)
        distances.append((1.-match).mean(-1).clamp_min(0.))
    return (*obs,hit,level,prob,torch.stack(distances,-1),tile_targets(data))


def replay_plan(hit,ids,seed):
    """Keep every original pair. Reserve twelve additional channel slots per update."""
    steps=len(ids)
    slots=74*torch.arange(steps)[:,None]+torch.arange(36)
    if hit.shape!=(steps*74,m.ACTIONS) or ids.shape!=(steps,36,4):
        raise ValueError("Unpaired training bank")
    pos=slots.flatten()
    packet=ids[:,:,0].flatten()
    paired=torch.stack((hit[pos],hit[pos+36]),1)
    anchor=paired[:,:,:1]
    rescue=(~anchor&paired[:,:,1:]).any(2)
    harm=(anchor&~paired[:,:,1:]).any(2)
    eligible=[rescue.any(1),harm.any(1)]
    rng=torch.Generator().manual_seed(seed)
    source=dict(pairs=len(pos),physical=int(packet.unique().numel()),
                rescue_obs=int(rescue.sum()),harm_obs=int(harm.sum()),
                all_correct=int(paired.all(2).sum()),all_wrong=int((~paired).all(2).sum()))
    chunks=[]
    for name,mask in zip(("rescue","harm"),eligible,strict=True):
        which=mask.nonzero().flatten()
        if not len(which):
            raise ValueError("No measured action events in "+name)
        code,index,counts=torch.unique(packet[which],return_inverse=True,return_counts=True)
        source[name+"_pairs"]=len(which)
        source[name+"_packets"]=len(code)
        # Equal chance per eligible physical packet, then per eligible channel.
        sample=torch.multinomial(counts[index].double().reciprocal(),steps*6,
                                 replacement=True,generator=rng)
        chunks.append(which[sample].view(steps,6))
    plans={"none":None,"uniform":torch.randint(len(pos),(steps,12),generator=rng),
           "event":torch.cat(chunks,1)}
    info={}
    for mode,choice in plans.items():
        chosen=choice.flatten() if choice is not None else torch.empty(0,dtype=torch.long)
        info[mode]=dict(**source,extra_pairs=len(chosen),extra_unique=int(chosen.unique().numel()),
                        extra_packets=int(packet[chosen].unique().numel()),
                        extra_rescue=int(rescue[chosen].sum()),extra_harm=int(harm[chosen].sum()),
                        extra_all_correct=int(paired[chosen].all(2).sum()),
                        extra_all_wrong=int((~paired[chosen]).all(2).sum()),
                        extra_scenes=(2*torch.bincount(ids[:,:,3].flatten()[chosen],minlength=6)).tolist())
        picked=slots if choice is None else torch.cat((slots,pos[choice]),1)
        plans[mode]=torch.cat((picked,picked+36,slots[:,:2]+72),1)
    return plans,info


def pair_loss(score,hit,level,weight):
    # Each correct-vs-wrong pair contributes symmetrically. Only once per pair.
    gap=m.edge(score)
    good=hit[:,:,None]&~hit[:,None,:]
    rank=(weight[:,None,None]*good*F.softplus(-gap/.18)).sum()/(good.sum()+4.)
    target=.7*(m.edge(level)/.12).tanh()+.3*m.edge(hit.float())
    fit=(weight[:,None,None]*F.smooth_l1_loss(gap,target,beta=.1,reduction="none")).mean()
    return rank,fit


def noise_order(score,gain,weight):
    n=(len(score)-2)//2
    if len(score)!=2*n+2:
        raise ValueError("Noise twins or clean controls are missing")
    x,y=gain[:n],gain[n:2*n]
    mask=((x>.05)&(y<-.05))|((x<-.05)&(y>.05))
    order=(score[:n]-score[n:2*n])*(x-y).sign()
    support=torch.minimum(weight[:n],weight[n:2*n])[:,None]
    return (mask*support*F.softplus(-order/.18)).sum()/(mask.sum()+3.)


def loss_for(head,data):
    context,local,features,hit,level,trust,dist,noise=data
    cfg=head.cfg
    score,aux,pred=head((context,local,features))
    k=score.size(1)
    hit,level,dist=hit[:,:k],level[:,:k],dist[:,:k]
    gain=.7*((level-level[:,:1])/.12).tanh()+.3*(hit.float()-hit[:,:1].float())
    weight=.25+.75*trust
    rank=opposite=sim=feature=score.new_zeros(())
    if cfg["pairwise"]:
        rank,fit=pair_loss(score,hit,level,weight)
    else:
        fit=(weight[:,None]*F.smooth_l1_loss(score,gain,beta=.1,reduction="none")).mean()
    if cfg["noise_order"]:
        opposite=noise_order(score,gain,weight)
    if cfg["noise_target"]:
        sim=F.smooth_l1_loss(pred,noise,beta=.1)
    if cfg["feature"]:
        target=(dist[:,:1]-dist)/(dist[:,:1]+dist+.001)
        estimate=(aux-aux[:,:1]).tanh()
        elem=F.smooth_l1_loss(estimate,target,beta=.1,reduction="none")
        feature=(elem if cfg["feature"]==8 else elem[:,:,cfg["feature"]-1]).mean()
    loss=.15*fit+.035*rank+.015*opposite+.08*sim+.12*feature
    with torch.no_grad():
        choice=m.select_index(score,cfg)
        picked=hit.gather(1,choice[:,None]).flatten()
        fix=(picked&~hit[:,0]).float().mean()
        damage=(~picked&hit[:,0]).float().mean()
        changed=(choice!=0).float().mean()
    return loss,torch.stack((loss,fit,rank,opposite,sim,feature,fix,damage,changed)).detach()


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
    reader=Features(side,ref)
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
    reader.close()
    guard.end_reader(ref)
    measure_seconds=time.monotonic()-start
    ids=torch.stack(packet)
    table=tuple(torch.cat(t) for t in zip(*bank,strict=True))
    del bank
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
    model.heads.train()
    opts=[optimizer(head.parameters()) for head in model.heads]
    schedulers=[torch.optim.lr_scheduler.CosineAnnealingLR(opt,150*head.cfg["draws"],eta_min=.000025)
                for opt,head in zip(opts,model.heads,strict=True)]
    history=[[] for _ in model.heads]
    for start_step in (0,600):
        offset=0 if start_step==0 else 18
        for chunk in range(8):
            total=torch.zeros((N-offset,len(FIELDS)),device="cuda")
            for ix in range(chunk*75,(chunk+1)*75):
                batch={}
                for i in range(offset,N):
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
        if schedulers[i].last_epoch!=draws*150 or len(history[i])!=draws*2:
            raise ValueError("Update mismatch")
        audit=[exposure[t][cfg["replay"]] for t in range(0,150*draws,600)]
        counts=dict(U=dict(packets=600,unique=600*18*draws,noise_pairs=600*9*draws,clean=600*draws//2,
                           corrupt=600*18*draws,scenes=(draws*scenes).tolist()),
                    receiver_slots=torch.bincount(ids[:,1]).tolist())
        params=parameter_counts(model,model.heads[i])
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history[i],fields=FIELDS,
               params=params["g_params"],trainable=params["g_trainable"],pack_params=params["pack_params"],
               exposure=audit,measure_seconds=measure_seconds,
               seconds=short_seconds if draws==4 else seconds,group_seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def smoke(side):
    key=ARMS[-N]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=Features(side,ref)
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
    obs=refresh[0]
    dataset=measure(model,reader,project,refresh)
    if dataset[2].shape!=(74,m.ACTIONS,16,19) or dataset[6].shape!=(74,m.ACTIONS,7):
        raise ValueError("Malformed IQ observations or branch measurements")
    idx=torch.cat((torch.arange(36),torch.arange(12),torch.arange(36,72),
                   torch.arange(36,48),torch.arange(72,74))).cuda()
    larger=tuple(t.index_select(0,idx) for t in dataset)
    fitlog=torch.stack([update(head,opt,dataset if head.cfg["replay"]=="none" else larger)
                        for head,opt in zip(model.heads,opts,strict=True)])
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
