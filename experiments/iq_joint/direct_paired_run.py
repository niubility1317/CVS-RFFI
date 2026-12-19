"""Physically separated generation, utility learning and packet-cluster calibration."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import direct_paired as m
import branch_impact_run as pool
import margin_transfer_run as earlier
import packet_diversity_run as fixed
import edit_risk_run as risk
from direct_paired import ARMS,Recovery,choose,first,group,N,config,BINS,rms
from branch_calibration_run import branch
from complex_wave_run import normalized_target,energy,batches
from dynamic_replay_run import blocks
from fingerprint_preserve import FrozenReadout,SEQ,PA,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy

RUN="20261219-phase1-iq-direct-paired-wisig-lora-m128-r148"
SHARDS=8
EPOCHS=4
SEED=2026124101
DRAW=2026124111
BATCH=74
STEPS=2400
POLICY_STEPS=1200
FIELDS=("loss","wave","separation","level","identity","preserve","drift","pooled","twins",
        "fix","harm","rms","channel","local","gradient")
evaluate=partial(risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(risk.stats,actions=N)


def source_meta(side):
    prior=fixed.metadata(side,"PDV0")
    return dict(side=side,seed=SEED,draw_seed=DRAW,reader_seed=prior["reader_seed"],parent="PDV4",
                bank=(b.RUNS/RUN/side).as_posix(),physical_source=b.source_parent(side).as_posix(),
                sources=prior["sources"]+[(b.RUNS/fixed.RUN/side/"PDV0"/"final.pt").as_posix()],
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False)


def metadata(side,key):
    cfg=config(key)
    return dict(**source_meta(side),stage=key,origin=first(key),shared_prediction=first(key),
                epochs=EPOCHS,steps=STEPS,updates=STEPS if key==first(key) else 0,
                policy_updates=POLICY_STEPS,batch=BATCH,packets=4800 if cfg["expanded"] else 1200,
                score_packets=1200,calibration_packets=600,choices=N+1,paired=True,
                rule=m.RULES[ARMS.index(key)%8],**cfg)


def assemble(side,key):
    prior=branch(side,fixed,"PDV0")
    prior.key="PDV4"
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],prior)


def allocation(groups,mates,nl):
    main=earlier.fresh(groups,mates,nl)
    prior=fixed.partners(groups,mates,nl).ravel()
    taken=np.r_[main.ravel(),prior]
    free=(np.arange(len(mates))<mates)&(np.arange(len(mates))>=nl)
    free[taken]=False
    free[mates[taken]]=False
    rng=np.random.default_rng(DRAW)
    add=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),1080,replace=False).reshape(8,135)
                  for g in np.unique(groups)],axis=1)
    result=np.concatenate((main,add),2)
    if (result.shape!=(8,5,165) or np.unique(result).size!=6600 or np.any(result<nl)
            or np.intersect1d(result,mates[result]).size or np.intersect1d(result,np.r_[prior,mates[prior]]).size
            or not np.array_equal(groups[result],np.broadcast_to(np.unique(groups)[None,:,None],result.shape))):
        raise ValueError("Source packet role, receiver or channel partner overlap")
    return result


def ids_for(side):
    src=b.source_parent(side)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    return allocation(pool.load_order(side,src,mates,nl)[0],mates,nl)


def pieces(ids):
    return [ids[:,i:i+30].reshape(-1) for i in range(0,165,30)]


def native(side,index):
    # The existing full bank excludes all 300 held U IDs before assigning mates.
    # Slot 24 contains the clean packet; get new noises from the measured variance.
    seen={k:[] for k in [*range(18),24]}
    for x,y,s,info,_ in pool.source_batches(side,index,sampler=allocation,draw=DRAW):
        k=int(info[0,2])
        if k==24:
            seen[k].append((x.cpu(),info.cpu()))
        elif k<18:
            seen[k].append((s.cpu(),rms(y-s).cpu(),info.cpu()))
    clean,keys=[torch.cat(v) for v in zip(*seen[24],strict=True)]
    ids=ids_for(side)[index]
    if not np.array_equal(keys[:,0].tolist(),ids.flatten()):
        raise ValueError("Wrong physical clean order")
    grouped=[[torch.cat(v) for v in zip(*seen[k],strict=True)] for k in range(18)]
    signal,scale,info=[torch.stack(v,1) for v in zip(*grouped,strict=True)]
    if (not torch.equal(info[:,:,:2],keys[:,None,:2].expand(-1,18,-1)) or
            not torch.equal(info[:,:,2],torch.arange(18).expand(825,-1)) or
            not torch.equal(F.one_hot(info[:,:,3].long(),6).sum(1),torch.tensor([2,2,4,2,2,6]).expand(825,-1))):
        raise ValueError("Incorrect scene, channel or receiver")
    for ix in pieces(np.arange(825).reshape(5,165)):
        pos=torch.tensor(ix.tolist())
        yield clean[pos],signal[pos].flatten(0,1),scale[pos].flatten(0,1),info[pos].flatten(0,1)


@torch.no_grad()
def pack(model,x,s,scale,ids,index,block,side):
    chunk=48 if side=="lora" else 256
    def correct(t):
        return torch.cat([model.parent(v.cuda()).cpu() for v in t.split(chunk)])
    gen=torch.Generator().manual_seed(DRAW+100*index+block)
    raw=[]
    for _ in range(4 if block==0 else 1):
        obs=s[None]+scale[None]*torch.randn(2,*s.shape,dtype=s.dtype,generator=gen)
        prior=correct(obs.flatten(0,1)).view_as(obs)
        if not (torch.isfinite(prior).all() and torch.isfinite(obs).all()) or torch.equal(obs[0],obs[1]):
            raise FloatingPointError("Invalid noise or anchor")
        raw.append((obs,prior))
    return dict(x=x,a=correct(x),s=s,q=correct(s),ids=ids,raw=raw)


def prepare(side,index):
    model=assemble(side,ARMS[0]).eval().cuda()
    values=[]
    for g,data in enumerate(native(side,index)):
        values.append(pack(model,*data,index,g,side))
        print("BLOCK",side,index,g,len(values[-1]["x"]),flush=True)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(meta=source_meta(side),index=index,blocks=values),f)


def cache(side,index,selected):
    path=b.RUNS/RUN/side/f"shard{index}.pt"
    info=torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
    if info['index']!=index or info['meta']!=source_meta(side):
        raise ValueError("Wrong cache or parent")
    for j,(q,ids) in enumerate(zip(info['blocks'],pieces(selected),strict=True)):
        if (len(q['raw'])!=(4 if j==0 else 1) or len(q['x'])!=len(ids)
                or not torch.equal(q['ids'][:,0],torch.tensor(ids.tolist()).repeat_interleave(18))):
            raise ValueError("Mismatched packet assignment")
    return info['blocks']


def schedule(expanded,epoch,shard):
    if not expanded:
        return 0,epoch
    # First draw at every packet, four disjoint equally sized physical blocks.
    return (epoch+shard)%4,0


def items(q,pair,slot,single):
    y,a=q['raw'][pair]
    def dual(t,z):
        return torch.cat((t[:,slot].flatten(0,1),z[single])).cuda()
    def shared(t,z):
        return torch.cat((t[slot],t[slot],z[single])).cuda()
    ix=torch.cat((slot//18,slot//18,single))
    return (dual(y,q['x']),dual(a,q['a']),shared(q['s'],q['x']),shared(q['q'],q['a']),q['x'][ix].cuda())


def readout(reader,project,side,wave):
    groups=[]
    for batch in wave.split(56 if side=="lora" else 256):
        logits,_,features,*_=reader(project(batch))
        groups.append((logits,features[:,:,[SEQ,PA]]))
    return tuple(torch.cat(t) for t in zip(*groups,strict=True))


def drift(logits,prior,labels):
    # Discourage one class consistently receiving mass from several other classes.
    shift=(logits-prior)
    shift=shift-shift.mean(1,True)
    assignment=F.one_hot(labels,logits.size(1)).float()
    groups=assignment.T@shift/assignment.sum(0).clamp_min(1)[:,None]
    mean=shift.mean(0,True)
    return mean.square().mean()+.25*groups.square().mean()


def angular(z,clean,pooled):
    if pooled:
        z=z.mean(1,True)
        clean=clean.mean(1,True)
    return (1.-F.cosine_similarity(z,clean,dim=-1)).mean((1,2))


def objective(model,key,reader,project,side,data):
    y,a,s,quiet,x=data
    cfg=config(key)
    edits,_,level=model.editor.edits(y,a,cfg['tangent'])
    scale=rms(a)
    d=edits.sum(1)
    restored=a+d
    goal=normalized_target(side,x,a)
    stable=normalized_target(side,quiet,a)
    def relative(gap,edit):
        return (energy(gap+edit)-energy(gap))/(energy(gap)+.02)
    delta=d/scale
    wave=relative((a-goal)/scale,delta).mean()+6.*energy(delta).mean()
    separation=.5*(relative((stable-goal)/scale,edits[:,0]/scale).mean()+
                     relative((a-stable)/scale,edits[:,1]/scale).mean())
    # Exact simulator signal vs received noise in 16 temporal blocks.
    ratio=(blocks(y-s)/(blocks(s)+1.e-6)).log1p().clamp_max(5.)
    noise=F.smooth_l1_loss(level,ratio)
    zero=wave.new_zeros(())
    identity=preserve=bias=rep=twins=fix=harm=zero
    if cfg['identity']:
        with torch.no_grad():
            clean_z,clean_f=readout(reader,project,side,x)
            prior,prior_f=readout(reader,project,side,a)
            trust,labels=clean_z.softmax(1).max(1)
            gap=margin(prior,labels)
        z,f=readout(reader,project,side,restored)
        now=margin(z,labels)
        # Only pay a margin retreat penalty where the prior agreed with the clean decision.
        good=prior.argmax(1)==labels
        protect=F.relu(gap.clamp(0.,2.)-now-.015)*good
        identity=(trust*(F.softplus(-now)-F.softplus(-gap))).mean()
        preserve=(trust*protect).mean()
        before=angular(prior_f,clean_f,cfg["pooled"])
        after=angular(f,clean_f,cfg["pooled"])
        rep=(trust*(after-before)/(before.clamp_min(0.)+.05)).mean()
        if cfg["balance"]:
            bias=drift(z,prior,labels)
        if cfg["twins"]:
            if len(y)!=74:
                raise ValueError("Two clean controls and 36 ordered noise pairs required")
            def paired(v):
                return v[:36]-v[36:72]
            dist=energy(paired(a/scale))
            change=energy(paired(restored/scale))
            twins=((change-dist)/(dist+.03)).mean()
            twins=twins+.15*F.smooth_l1_loss(paired(z),torch.zeros_like(z[:36]),beta=.5)
        hit=z.detach().argmax(1)==labels
        fix=(hit&~good).float().mean()
        harm=(~hit&good).float().mean()
    loss=wave+.15*separation+.06*noise+.30*identity+.32*preserve+.25*rep+.25*bias+.10*twins
    details=[loss,wave,separation,noise,identity,preserve,bias,rep,twins,fix,harm,
             energy(delta).sqrt().mean(),energy(edits[:,0]/scale).sqrt().mean(),
             energy(edits[:,1]/scale).sqrt().mean()]
    return loss,torch.stack(details).detach()


def generator_step(model,key,opt,reader,project,side,data):
    opt.zero_grad(set_to_none=True)
    loss,record=objective(model,key,reader,project,side,data)
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(model.editor.field.parameters(),1.,error_if_nonfinite=True)
    if not record.isfinite().all():
        raise FloatingPointError("Invalid generator update")
    opt.step()
    return torch.cat((record,g.reshape(1)))


@torch.no_grad()
def evaluate_options(model,reader,project,side,y,a,labels):
    waves,features=model.editor.observe(y,a,model.protect)
    options=torch.cat((a[:,None],waves),1)
    z,_=readout(reader,project,side,options.flatten(0,1))
    z=z.view(len(y),N+1,-1)
    hit=z.argmax(2)==labels[:,None]
    state=2*hit[:,:1].long()+hit[:,1:].long()
    return features,state


@torch.no_grad()
def policy_set(model,reader,project,side,bank,block):
    if block not in (4,5):
        raise ValueError("The policy may never use the generator fitting packets")
    output=[]
    for i,shard in enumerate(bank):
        q=shard[block]
        y,a=q["raw"][0]
        n=len(q['x'])
        y=torch.cat((y.flatten(0,1),q['x']))
        a=torch.cat((a.flatten(0,1),q['a']))
        labels=readout(reader,project,side,q["x"].cuda())[0].argmax(1)
        ix=torch.cat((torch.arange(n).repeat_interleave(18).repeat(2),torch.arange(n)))
        ids=torch.cat((q["ids"][:,0].repeat(2),q["ids"][::18,0]))
        scenes=torch.cat((q["ids"][:,3].repeat(2),torch.full((n,),6)))
        if len(y)!=n*37 or not torch.equal(q["ids"][::18,0][ix],ids):
            raise ValueError("Physical order lost during policy measurement")
        for j in range(0,len(y),48 if side=="lora" else 192):
            sl=slice(j,j+(48 if side=="lora" else 192))
            features,state=evaluate_options(model,reader,project,side,y[sl].cuda(),a[sl].cuda(),
                                              labels[ix[sl].cuda()])
            output.append((features,state,ids[sl].cuda(),scenes[sl].cuda()))
        print("POLICY_MEASUREMENT",side,block,i,flush=True)
    result=tuple(torch.cat(t) for t in zip(*output,strict=True))
    count=1200 if block==4 else 600
    if (result[0].shape!=(count*37,688) or result[2].unique().numel()!=count or
            not result[0].isfinite().all() or torch.bincount(result[3]).tolist()!=
            [count*j for j in (4,4,8,4,4,12,1)]):
        raise ValueError("Wrong amount of utility or calibration data")
    return result


def policy_loss(logits,states):
    ce=F.cross_entropy(logits[:,:,:4].transpose(1,2),states)
    moved=((states==1)|(states==2)).float()
    direction=F.binary_cross_entropy_with_logits(logits[:,:,4],(states==1).float(),reduction="none")
    conditional=(moved*direction).sum()/moved.sum().clamp_min(1.)
    return ce+.35*conditional


def fit_selector(selector,data):
    x,states,_,_=data
    selector.center.copy_(x.mean(0))
    selector.scale.copy_(x.std(0).clamp_min(.0001))
    optimizer=torch.optim.AdamW(selector.parameters(),lr=.0005,weight_decay=.002,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,POLICY_STEPS,eta_min=.00003)
    rng=torch.Generator(device=x.device).manual_seed(SEED+15)
    log=[]
    for epoch in range(8):
        total=x.new_zeros(())
        for j in torch.randperm(len(x),device=x.device,generator=rng).view(150,296):
            optimizer.zero_grad(set_to_none=True)
            loss=policy_loss(selector(x[j]),states[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(selector.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            sched.step()
            total+=loss.detach()
        log.append(float(total/150))
    if not np.isfinite(log).all() or sched.last_epoch!=POLICY_STEPS:
        raise FloatingPointError("Invalid selector fit")
    return log


def monotone(net,mass):
    # Pool adjacent bins with inverted empirical utility. The number of bins is fixed.
    pools=[]
    for i,(x,n) in enumerate(zip(net,mass,strict=True)):
        pools.append([i,i+1,x,n])
        while len(pools)>=2 and (pools[-1][3]==0 or pools[-2][3]==0 or
                                 pools[-2][2]*pools[-1][3]>pools[-1][2]*pools[-2][3]):
            a,b=pools[-2:]
            pools[-2:]=[[a[0],b[1],a[2]+b[2],a[3]+b[3]]]
    return pools


@torch.no_grad()
def calibrate(selector,data):
    x,states,ids,scenes=data
    raw=m.expected(selector(x))
    _,packet=ids.unique(return_inverse=True)
    n=int(packet.max())+1
    weights=x.new_tensor([.25,.25,.125,.25,.25,1./12.,1.])[scenes]
    # All seven scenes get equal total weight per physical packet.
    edges=torch.arange(1,BINS,device=x.device,dtype=x.dtype)/BINS
    selector.cuts.copy_(torch.quantile(raw,edges,dim=0).T)
    bins=(raw[:,:,None]>selector.cuts[None]).long().sum(2)
    labels=(states==1).float()-(states==2).float()
    info=[]
    for arm in range(N):
        index=packet*BINS+bins[:,arm]
        def accum(v):
            return torch.bincount(index,weights=v,minlength=n*BINS).view(n,BINS).double()
        mass=accum(weights)
        net=accum(weights*labels[:,arm])
        if not torch.allclose(mass.sum(1),torch.full((n,),7.,dtype=torch.float64,device=x.device),atol=1.e-5):
            raise ValueError("Invalid packet mass")
        for lo,hi,value,den in monotone(net.sum(0).tolist(),mass.sum(0).tolist()):
            if den==0:
                raise ValueError("Degenerate calibration bin")
            rate=value/den
            residual=net[:,lo:hi].sum(1)-rate*mass[:,lo:hi].sum(1)
            se=float(residual.norm())*(n/(n-1))**.5/den
            selector.utility[arm,lo:hi]=rate
            selector.lower[arm,lo:hi]=rate-se
            info.append(dict(action=arm+1,start=lo,end=hi,rate=rate,se=se,weight=den,
                             packets=int((mass[:,lo:hi].sum(1)>0).sum())))
    return info


def smoke(side):
    key=ARMS[-8]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    # Read a no-query group of current same-side U packets and actual simulated channels.
    x,y,s,info,_=next(pool.source_batches(side,0,sampler=allocation,draw=DRAW))
    assert (info[:,0]>=b.ROLES[side][0]).all()
    x=x[:38]
    s=s[:36]
    original=y[:36]
    obs=torch.cat((original,s+rms(original-s)*torch.randn_like(s),x[-2:]))
    clean=torch.cat((x[:36],x))
    signal=torch.cat((s,s,x[-2:]))
    with torch.no_grad():
        a=model.parent(obs)
        quiet=model.parent(signal)
    step=generator_step(model,key,field_optimizer(model),reader,project,side,(obs,a,signal,quiet,clean))
    target=readout(reader,project,side,clean)[0].detach().argmax(1)
    feat,states=evaluate_options(model,reader,project,side,obs,a,target)
    loss=policy_loss(model.editor.selector(feat),states)
    loss.backward()
    if (step[-1]<=0 or not loss.isfinite() or any(p.grad is not None for p in model.parent.parameters())
            or not any(p.grad is not None and p.grad.norm()>0 for p in model.editor.selector.parameters())):
        raise ValueError("Incorrect isolated gradients")
    reader.close()
    with torch.no_grad():
        # Nonconstant parameters exercise calibration indexing without any query.
        model.editor.selector.utility[0].fill_(.1)
        model.editor.selector.lower[1].fill_(.1)
        parts=model.proposals(obs[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(obs[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
        direct,_=original_evaluate(model,group(key),obs[:12],ref,exact,side,selector=choose)
        out,_=evaluate(model,group(key),obs[:12],ref,exact,side)
        for t,u in zip(direct,out,strict=True):
            np.testing.assert_allclose(t,u,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(step[-1]),torch.cuda.max_memory_allocated()//2**20,flush=True)


def field_optimizer(model):
    return torch.optim.AdamW(model.editor.field.parameters(),lr=.0002,weight_decay=.001,fused=True)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key).eval().cuda()
    model.editor.field.train()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    selected=ids_for(side)
    bank=[cache(side,i,selected[i]) for i in range(SHARDS)]
    opt=field_optimizer(model)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    gen=torch.Generator().manual_seed(SEED)
    steps=0
    history=[]
    used=[]
    expanded=config(key)['expanded']
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            block,pair=schedule(expanded,epoch,j)
            q=bank[j][block]
            used.append(q['ids'])
            for slot,single in batches(gen):
                data=items(q,pair,slot,single)
                record=generator_step(model,key,opt,reader,project,side,data)
                sched.step()
                steps+=1
                total+=record
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,record[0].item(),round(time.monotonic()-start,2),flush=True)
        history.append((total/600).tolist())
    ids=torch.cat(used)
    n=4800 if expanded else 1200
    scenes=torch.bincount(ids[:,3])
    if steps!=STEPS or ids[:,0].unique().numel()!=n or scenes.tolist()!=[9600,9600,19200,9600,9600,28800]:
        raise ValueError("Incorrect paired step coverage")
    model.editor.field.requires_grad_(False).eval()
    elapsed=time.monotonic()-start
    scoring=policy_set(model,reader,project,side,bank,4)
    model.editor.selector.train()
    log=fit_selector(model.editor.selector,scoring)
    middle=time.monotonic()-start
    model.editor.selector.requires_grad_(False).eval()
    calibration=policy_set(model,reader,project,side,bank,5)
    if torch.cat((ids[:,0],scoring[2].cpu(),calibration[2].cpu())).unique().numel()!=n+1800:
        raise ValueError("Overlapping physical packets")
    bins=calibrate(model.editor.selector,calibration)
    reader.close()
    guard.end_reader(ref)
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    counts=dict(U=dict(packets=n,unique=172800,noise_pairs=86400,clean=4800,corrupt=172800,
                       scenes=(2*scenes).tolist()),receiver_slots=torch.bincount(ids[:,1]).tolist(),
                utility=dict(packets=1200,observations=44400),calibration=dict(packets=600,observations=22200))
    params=sum(p.numel() for p in model.parameters())
    per=sum(p.numel() for p in model.editor.parameters())
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,policy_loss=log,
               params=params,trainable=per,pack_params=params,seconds=seconds,peak_MiB=peak,
               field_seconds=elapsed,utility_seconds=middle-elapsed,calibration_seconds=seconds-middle,bins=bins))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[5:]))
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
