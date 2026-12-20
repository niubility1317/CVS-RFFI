"""Counterfactual identity and within-channel gain supervision on fixed, separate, same-side R150 generators."""
import sys,time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import peak_margin_run as old
import conditional_residual as m
from conditional_residual import ARMS,Recovery,choose,first,group,origin,N,config,rms
from direct_paired_run import cache,ids_for,pieces,items,earlier,drift
from complex_wave_run import normalized_target,energy,batches
from fingerprint_preserve import FrozenReadout,SEQ,TF,PA,RESPONSE,margin
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,policy,load

RUN="20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152"
SEED=2026124401
STEPS=600
FIELDS=("loss","wave","identity","preserve","drift","pairs","base_only","both_hit","raw_only","both_miss",
        "seq","tf","pa","response","twin","shrink","pool_margin","reliable","fix","harm","change",
        "novel_size","freq","time","variation","gradient")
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


BRANCHES=(SEQ,TF,PA,RESPONSE)


def readout(reader,project,side,wave):
    groups=[]
    for batch in wave.split(56 if side=="lora" else 256):
        z,h,features,*_=reader(project(batch))
        groups.append((z,h,features[:,:,BRANCHES].mean(1)))
    return tuple(torch.cat(t) for t in zip(*groups,strict=True))


def changed_margins(reader,h,prior_feat,current,labels):
    # Each row exchanges one native PAMF contribution while keeping its other terms.
    changed=h[:,None]+(current-prior_feat)
    logits=reader.r.classify_features(changed.flatten(0,1))
    return margin(logits,labels.repeat_interleave(len(BRANCHES))).view(len(h),len(BRANCHES))


def strata_cost(now,before,anchor_ok,raw_ok,weight):
    # Four disjoint source proxy groups. Protect only correct anchors, and reward
    # rescuing misses instead of penalizing every departure from the old prediction.
    protect=F.relu(before.clamp(0.,1.5)-now-.015)
    rescue=F.softplus(-now)-F.softplus(-before)
    def group(mask,cost):
        return (weight*cost*mask).sum()/(mask.sum()+3.)
    return torch.stack((group(anchor_ok&~raw_ok,protect),group(anchor_ok&raw_ok,protect),
                        group(~anchor_ok&raw_ok,rescue),group(~anchor_ok&~raw_ok,rescue)))


def branch_cost(delta,teaching,anchor_ok,weight):
    # For reliable hits, suppress harmful changes. For misses, ask for improvement
    # only on branches where both clean and noise-free substitutions improve the margin.
    keep=F.relu(-delta-.01)
    goal=teaching.clamp(0.,.4)
    recover=(F.relu(goal-delta)-goal)*(goal>0.)
    per=torch.where(anchor_ok[:,None],keep,recover)
    return (per*weight[:,None]).mean(0)


def twin_center(weights,*,clean_controls=2):
    if clean_controls not in (0,2) or len(weights)!=72+clean_controls:
        raise ValueError("Expected two sets of 36 gains and the declared clean controls")
    mid=.5*(weights[:36]+weights[36:72])
    return torch.cat((mid,mid))


def twin_cost(reader,project,side,a,d,w,extra,goal,now,labels,weight,level,*,clean_controls=2):
    # Re-evaluate the same IQ with the within-channel mean gains. The model never
    # receives its partner's waveform or statistics on the forward path.
    with torch.no_grad():
        common=twin_center(w,clean_controls=clean_controls)
        obs=a[:72]
        alt=obs+m.gain_edit(obs,d[:72],common)+extra[:72]
        pooled=margin(old.readout(reader,project,side,alt)[0],labels[:72])
        current=obs+m.gain_edit(obs,d[:72],w[:72])+extra[:72]
        base=energy((obs-goal[:72])/rms(obs))
        def err(y):
            return energy((y-goal[:72])/rms(obs))
        advantage=(err(current)-err(alt))/(base+.002)
        # Penalize excess draw sensitivity if pooling helps the reference or the
        # waveform. A confident identity decline under pooling vetoes shrinkage.
        gap=pooled-now[:72]
        signal=(weight[:72]*gap/.035+advantage/.002).clamp(-4.,4.)
        veto=(gap<-.03)&(weight[:72]>.5)
        shrink=torch.sigmoid(signal)*(~veto)*(.25+.75*level[:72])
    discrepancy=F.smooth_l1_loss(w[:72],common,beta=.15,reduction="none").mean((1,2))
    return (shrink*discrepancy).mean(),shrink.mean(),gap.mean()


@torch.no_grad()
def prepare(model,reader,project,side,data):
    y,a,s,quiet,x=data
    d,features=model.inputs(y,a)
    goal=normalized_target(side,x,a)
    clean,_,clean_feat=readout(reader,project,side,x)
    prior,h,base_feat=readout(reader,project,side,a)
    stable,_,quiet_feat=readout(reader,project,side,quiet)
    raw=old.readout(reader,project,side,y)[0]
    trust,labels=clean.softmax(1).max(1)
    baseline=margin(prior,labels)
    raw_ok=raw.argmax(1)==labels
    reliable=stable.argmax(1)==labels
    weight=trust*reliable
    teach=torch.minimum(changed_margins(reader,h,base_feat,clean_feat,labels),
                        changed_margins(reader,h,base_feat,quiet_feat,labels))-baseline[:,None]
    noise=energy(y-s)
    level=noise/(noise+.02*energy(s)+1.e-9)
    return d,features,goal,labels,trust,prior,h,base_feat,baseline,raw_ok,weight,teach,level


def loss_for(head,i,reader,project,side,a,state):
    d,features,goal,labels,trust,prior,h,base_feat,baseline,raw_ok,weight,teach,level=state
    change,w,extra=head(a,d,features)
    scale=rms(a)
    error=(a-goal)/scale
    wave=((energy(error+change/scale)-energy(error))/(energy(error)+.02)).mean()+6.*energy(change/scale).mean()
    z,_,candidate=readout(reader,project,side,a+change)
    now=margin(z,labels)
    good=prior.argmax(1)==labels
    confidence=trust if i<4 else .25*trust+.75*weight
    identity=(confidence*(F.softplus(-now)-F.softplus(-baseline))).mean()
    preserve=(confidence*F.relu(baseline.clamp(0.,2.)-now-.015)*good).mean()
    bias=drift(z,prior,labels)
    pairs=old.pair_cost(z,prior,labels)
    loss=wave+.30*identity+.32*preserve+.25*bias+.09*pairs
    split=strata_cost(now,baseline,good,raw_ok,weight)
    if i>=4:
        loss=loss+.13*split[0]+.05*split[1]+.06*split[2]+.07*split[3]
    layers=wave.new_zeros(len(BRANCHES))
    if i in (6,7):
        delta=changed_margins(reader,h,base_feat,candidate,labels)-baseline[:,None]
        layers=branch_cost(delta,teach,good,weight)
        loss=loss+.38*layers.mean()
    twin=shrink=gap=wave.new_zeros(())
    if i in (5,7):
        twin,shrink,gap=twin_cost(reader,project,side,a,d,w,extra,goal,now,labels,weight,level)
        loss=loss+.06*twin
    hit=z.detach().argmax(1)==labels
    stats=[loss,wave,identity,preserve,bias,pairs,*split,*layers,twin,shrink,gap,weight.mean(),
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
        z,h,f=readout(reader,project,side,obs[:12])
        torch.testing.assert_close(h,f.sum(1),atol=.00003,rtol=.0003)
        torch.testing.assert_close(z,reader.r.classify_features(h),atol=.00003,rtol=.0003)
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
