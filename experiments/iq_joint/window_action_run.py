"""Per-window paired supervision on fixed, separate, same-side R150 generators."""
import sys,time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin_run as old
import window_action as m
from window_action import ARMS,Recovery,choose,first,group,origin,N,config,rms,tiles
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import normalized_target,energy,batches
from fingerprint_preserve import FrozenReadout,RESPONSE,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261220-phase1-iq-window-action-wisig-lora-m128-r151"
SEED=2026124401
STEPS=600
FIELDS=("loss","wave","identity","preserve","drift","pairs","action","coupled","delta","disagreement",
        "peak","moved","fix","harm","change","novel_size","freq","time","variation","gradient")
evaluate=partial(old.risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(old.risk.stats,actions=N)


def metadata(side,key):
    src=old.metadata(side,origin(key))
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),source_field=origin(key),
                sources=src["sources"]+[(b.RUNS/old.RUN/side/origin(key)/"final.pt").as_posix()],
                bank=src["bank"],physical_source=src["physical_source"],draw_seed=src["draw_seed"],
                parent="PDV4",reader_seed=src["reader_seed"],seed=SEED,steps=STEPS,
                updates=STEPS,batch=74,packets=1200,paired=True,choices=N,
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


def oracle_weight(edits,target):
    # Independent real gain for each complex template, constrained to [-0.5,1.5].
    # Solve the exact box-constrained two-column LS problem before interpolation/projection.
    left,right=tiles(edits[:,0]),tiles(edits[:,1])
    residual=tiles(target)
    def dot(u,v):
        return (u*v.conj()).real.mean(-1)
    p,q,r0=dot(left,left),dot(right,right),dot(left,right)
    u,v=dot(left,residual),dot(right,residual)
    ridge=.01*(p+q)+1.e-9
    p=p+ridge
    q=q+ridge
    u=u+.5*ridge
    v=v+.5*ridge
    det=p*q-r0.square()
    clip=lambda a:a.clamp(-.5,1.5)
    pairs=[(clip((q*u-r0*v)/det),clip((p*v-r0*u)/det))]
    for b0 in [-.5,1.5]:
        ones=torch.full_like(p,b0)
        pairs.extend(((ones,clip((v-b0*r0)/q)),(clip((u-b0*r0)/p),ones)))
    pairs.append((torch.full_like(p,.5),torch.full_like(q,.5)))
    losses=torch.stack([p*x*x+q*y*y+2*r0*x*y-2*u*x-2*v*y for x,y in pairs])
    winner=losses.argmin(0,keepdim=True)
    return torch.stack([torch.stack(c).gather(0,winner).squeeze(0) for c in zip(*pairs)],1)


def targets(side,data,d):
    y,a,s,quiet,x=data
    scale=rms(a)
    goal=normalized_target(side,x,a)
    stable=normalized_target(side,quiet,a)
    joint=oracle_weight(d/scale[:,None],(goal-a)/scale)
    def fit1(w,t):
        template=tiles(w/scale)
        signal=tiles(t/scale)
        size=template.abs().square().mean(-1)
        ridge=.01*size+1.e-9
        return (((template*signal.conj()).real.mean(-1)+.5*ridge)/(size+ridge)).clamp(-.5,1.5)
    split=torch.stack((fit1(d[:,0],goal-stable),fit1(d[:,1],stable-a)),1)
    x,z=[tiles(p/scale) for p in d.unbind(1)]
    xx,zz=energy(x),energy(z)
    dot=(x*z.conj()).real.mean(-1)
    distinct=(1.-dot.square()/(xx*zz+1.e-12)).clamp(0.,1.)
    size=torch.stack((xx,zz),1)
    weight=(size/(size+size.mean((1,2),True)*.20+1.e-7))*(.2+.8*distinct[:,None])
    return goal,split,joint,weight


def action_loss(i,w,d,scale,split,joint,weight):
    zero=w.new_zeros(())
    if i==0:
        return zero,zero,zero
    goal=split if i==1 else joint
    raw=F.smooth_l1_loss(w,goal,beta=.4,reduction="none")
    if i<3:
        return raw.mean(),zero,zero
    def effect(err):
        x=d/scale[:,None]
        power=x.abs().square().mean((1,2)).view(-1,1)
        delta=(x.reshape(len(x),2,16,-1)*err[:,:,:,None]).sum(1)
        return delta.abs().square().mean(-1)/(power+1.e-6)
    # Use the actual complex change to give low weight to nearly-null coefficient combinations.
    fit=effect(w-joint).mean()
    paired=zero
    if i>=4:
        if len(w)!=74:
            raise ValueError("Ordered noise pairs required")
        def diff(x):
            return x[:36]-x[36:72]
        paired=(F.smooth_l1_loss(diff(w),diff(joint),reduction="none",beta=.4)*
                torch.minimum(weight[:36],weight[36:72])).mean()
    return (weight*raw).mean(),fit,paired


def reference_at(reader,side,data,forced):
    """Use candidate IQ and native feature coordinates, changing only the reference index."""
    response=reader.r.response
    x=data.flatten(0,1) if side=="lora" else data
    idx=forced.flatten()
    z=torch.complex(x[:,0],x[:,1])
    feat=response(x).clone()
    if side=="lora":
        chirp=response.chirp.to(z.dtype)
        n=torch.arange(response.samples,device=x.device)
        correction=(-2j*torch.pi*idx[:,None]*n/response.fft_size).exp().to(z.dtype)
        gain=(z*chirp.conj()*correction).mean(-1)
        reference=torch.fft.fft(chirp)[response.bins]
        observed=torch.fft.fft(z*correction)[:,response.bins]
        aligned=observed*reference.conj()/reference.abs().square().clamp_min(1.e-6)
        rel=aligned*gain.conj()[:,None]/gain.abs().square().clamp_min(1.e-6)[:,None]
        quality=gain.abs().square()/z.abs().square().mean(-1).clamp_min(1.e-12)
    else:
        lo,hi=response.window
        w=z[:,lo:hi]
        cross=(w[:,20:]*w[:,:-20].conj()).sum(-1)
        omega=torch.atan2(cross.imag,cross.real+response.epsilon**2)/20
        n=torch.arange(80,device=x.device,dtype=x.dtype)
        corrected=w*torch.complex(torch.cos(-omega[:,None]*n),torch.sin(-omega[:,None]*n))
        mean=corrected.reshape(-1,4,20).mean(1)
        unit=mean/(energy(mean)+response.epsilon**2).sqrt()[:,None]
        bank=torch.complex(response.bank_real.to(x.dtype),response.bank_imag.to(x.dtype))
        gain=(unit@bank.conj().T/20).gather(1,idx[:,None]).squeeze(1)
        ref=torch.fft.fft(bank[idx],dim=-1)[:,response.tone_bins]
        observed=torch.fft.fft(unit,dim=-1)[:,response.tone_bins]
        transfer=observed*ref.conj()/ref.abs().square()
        rel=transfer*gain.conj()[:,None]/(gain.abs().square()+response.epsilon)[:,None]
        quality=gain.abs().square()
    residual=rel-1
    limited=residual/(1+residual.abs().square()/16).sqrt()
    width=2*limited.size(1)
    feat[:,:width]=torch.cat((limited.real,limited.imag),1)
    feat[:,width]=quality
    branch=reader.r.response_projection(feat)*reader.r.response_gain.tanh()
    return branch.reshape(len(data),-1,branch.size(-1))


@torch.no_grad()
def prepare(model,reader,project,side,data):
    y,a,s,quiet,x=data
    d,features=model.inputs(y,a)
    goal,split,joint,weight=targets(side,data,d)
    clean=old.readout(reader,project,side,x)[0]
    trust,labels=clean.softmax(1).max(1)
    prior,_,_,before=old.readout(reader,project,side,a,True)
    raw,stable=old.readout(reader,project,side,torch.cat((y,quiet)))[0].chunk(2)
    baseline=margin(prior,labels)
    reliable=stable.argmax(1)==labels
    conflict=(baseline>0)&(raw.argmax(1)!=labels)
    rescue=(baseline<0)&(raw.argmax(1)==labels)
    # Require support from the independently simulated noise-free view before promoting a raw rescue.
    guard_weight=trust*(conflict.float()+.5*rescue.float())*(.25+.75*reliable.float())
    protect=torch.maximum(baseline,margin(raw,labels)).clamp(0.,2.)
    return d,features,goal,split,joint,weight,labels,trust,prior,baseline,guard_weight,protect,before


def loss_for(head,i,reader,project,side,a,state):
    d,features,goal,split,joint,weight,labels,trust,prior,baseline,guard_weight,protect,before=state
    change,w,extra=head(a,d,features)
    scale=rms(a)
    action,coupled,delta=action_loss(i,w,d,scale,split,joint,weight)
    error=(a-goal)/scale
    wave=((energy(error+change/scale)-energy(error))/(energy(error)+.02)).mean()+6.*energy(change/scale).mean()
    z,h,current,scores=old.readout(reader,project,side,a+change,i==7)
    now=margin(z,labels)
    good=prior.argmax(1)==labels
    identity=(trust*(F.softplus(-now)-F.softplus(-baseline))).mean()
    preserve=(trust*F.relu(baseline.clamp(0.,2.)-now-.015)*good).mean()
    bias=drift(z,prior,labels)
    pairs=old.pair_cost(z,prior,labels)
    conflict=peak=moved=wave.new_zeros(())
    if i>=6:
        conflict=(guard_weight*F.relu(protect-now-.015)).mean()
    if i==7:
        with torch.no_grad():
            old_idx=before.argmax(-1)
            alternate=reference_at(reader,side,project(a+change),old_idx)
            parts=current.size(1)
            reset=h[:,None]+(alternate-current)/parts
            without=reader.r.classify_features(reset.flatten(0,1))
            effect=now[:,None]-margin(without,labels.repeat_interleave(parts)).view(len(a),parts)
        peak,moved,_,_=old.signed_peak_loss(scores,before,effect,"signed",trust)
    loss=(wave+.30*identity+.32*preserve+.25*bias+.09*pairs+.08*action+.05*coupled+
          .04*delta+.50*conflict+.02*peak)
    hit=z.detach().argmax(1)==labels
    stats=[loss,wave,identity,preserve,bias,pairs,action,coupled,delta,conflict,peak,moved,
           (hit&~good).float().mean(),(~hit&good).float().mean(),energy(change/scale).sqrt().mean(),
           energy(extra/scale).sqrt().mean(),w[:,0].mean(),w[:,1].mean(),w.std(2).mean()]
    return loss,torch.stack(stats).detach()


def train_batch(model,optimizers,reader,project,side,data):
    state=prepare(model,reader,project,side,data)
    records=[]
    for i,(head,opt) in enumerate(zip(model.heads,optimizers,strict=True)):
        opt.zero_grad(set_to_none=True)
        loss,diag=loss_for(head,i,reader,project,side,data[1],state)
        loss.backward()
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
    for j in torch.randperm(8,generator=gen).tolist():
        q=cache(side,j,selected[j])[4]
        used.append(q["ids"])
        total=torch.zeros(N,len(FIELDS),device="cuda")
        for slot,single in batches(gen):
            record=train_batch(model,optimizers,reader,project,side,items(q,0,slot,single))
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
    counts=dict(U=dict(packets=1200,unique=43200,noise_pairs=21600,clean=1200,corrupt=43200,
                       scenes=(2*scenes).tolist()),receiver_slots=torch.bincount(ids[:,1]).tolist())
    shared=sum(p.numel() for p in model.parameters() if not p.requires_grad)
    pack=sum(p.numel() for p in model.parameters())
    for i,k in enumerate(group(key)):
        trainable=sum(p.numel() for p in train[i].parameters())
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=[row[i] for row in history],fields=FIELDS,
               params=shared+trainable,trainable=trainable,pack_params=pack,seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def smoke(side):
    key=ARMS[-8]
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
        projected=project(obs[:12])
        native=reader(projected)[2][:,:,RESPONSE]
        idx=old.spectrum(side,reader.r.response,projected).argmax(-1)
        rebuilt=reference_at(reader,side,projected,idx)
        torch.testing.assert_close(rebuilt,native,rtol=.0003,atol=.00002)
    fitlog=train_batch(model,optimizers_for(model),reader,project,side,data)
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
