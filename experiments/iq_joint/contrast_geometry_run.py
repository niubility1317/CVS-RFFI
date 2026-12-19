"""Matched training for conditional pair choice and frozen PAMF feature differences."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import contrast_geometry as m
import native_pair_run as last
import complex_wave_run as previous
import edit_risk_run as risk
from contrast_geometry import ARMS,Recovery,choose,first,group,N,config,compare,GENERATOR
from margin_components_run import old,stored,replay
from fingerprint_preserve import FrozenReadout,SEQ,TF,PA,RESPONSE
from complex_wave_run import load_source,items,batches,support
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,load,policy

RUN="20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146"
SHARDS=8
EPOCHS=4
SEED=2026123901
BATCH=74
STEPS=2400
FIELDS=("loss","gain","events","conditional","clean","reference","absolute","delta","twin",
        "projection","replay","fix","harm","raw_only","base_only","active","replayed","grad")
evaluate=partial(risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    parent=last.metadata(side,GENERATOR)
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,redraw=parent["redraw"],draw_seed=parent["draw_seed"],
                reader_seed=parent["reader_seed"],parent="PDV4",generator=GENERATOR,
                sources=parent["sources"]+[(b.RUNS/last.RUN/side/GENERATOR/"final.pt").as_posix()],
                packets=1200,bank=parent["bank"],epochs=EPOCHS,steps=STEPS,
                updates=STEPS if key==first(key) else 0,policy_updates=STEPS,batch=BATCH,
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False,
                generator_updated=False,paired=True,choices=N+1,rule=m.RULES[ARMS.index(key)%8],
                **config(key))


def assemble(side,key):
    path=b.RUNS/last.RUN/side/GENERATOR
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in last.metadata(side,GENERATOR).items()):
        raise ValueError("Mismatched generator or training source")
    parent=load(path/"final.pt",last.Recovery(GENERATOR,b.N[side]))
    torch.manual_seed(SEED)
    model=Recovery(key,b.N[side],parent)
    if side=="lora":
        path=b.RUNS/"20261213-phase1-lora-pamf18-sat-m3-r02"/"F"/"pamf-2026092702"
        with np.load(path/"normalization.npz",allow_pickle=False) as stats:
            center,scale=stats["median"],stats["scale"]
            scale=np.maximum(scale,np.median(scale,axis=-1,keepdims=True))
            if not np.isfinite(center).all() or not np.isfinite(scale).all() or not (scale>0).all():
                raise ValueError("Invalid LoRa training normalization")
            model.frames.center.copy_(torch.tensor(center.tolist()))
            model.frames.scale.copy_(torch.tensor(scale.tolist()))
    return model


def outcomes(z,teacher,reliability):
    confidence,label=teacher.softmax(1).max(1)
    correct=(z.argmax(2)==label[:,None]).long()
    states=2*correct[:,m.LEFT]+correct[:,m.RIGHT]
    hard=compare(correct.float())
    soft=compare(support(z,label[:,None]))
    return states,.5*(hard+soft)*(confidence.square()*reliability*(.15+.85*reliability))[:,None]


@torch.no_grad()
def measure(model,reader,side,data):
    y,a,_,_,x,teacher,_,_,_,_,reliable=data
    waves=model.parent.editor.synthesis(y,a)[0]
    inputs=model.encode(a,waves)
    signal=torch.cat((inputs.flatten(0,1),model.frames(x)),0)
    logits=[]
    features=[]
    for batch in signal.split(64 if side=="lora" else 256):
        z,_,f,*_=reader(batch if side=="lora" else batch[:,0].contiguous())
        logits.append(z)
        features.append(F.normalize(f[:,:,[SEQ,TF,PA,RESPONSE]],dim=-1))
    all_feat=torch.cat(features)
    f=all_feat[:4*len(y)].reshape(len(y),4,-1,4,160)
    z=torch.cat(logits)[:4*len(y)].reshape(len(y),4,-1)
    states,gain=outcomes(z,teacher,reliable)
    return inputs,f,all_feat[4*len(y):],states,gain


def motion(x):
    # The two halves are independent draws on 36 identical packet channels.
    if len(x)!=BATCH:
        raise ValueError("A complete twin batch is required")
    return x[:36]-x[36:72]


def discrepancy(pred,target):
    # Normalize scale per teacher segment without privileging nearly zero displacements.
    n=target.norm(dim=-1)
    estimate=pred.norm(dim=-1)
    angle=1.-F.cosine_similarity(pred,target,dim=-1,eps=1.e-6)
    length=F.smooth_l1_loss((estimate-n)/(.05+n),torch.zeros_like(n),beta=.3,reduction="none")
    return (angle*n/(n+.04)+.35*length).mean()


class ConflictReplay:
    """Reservoir of the latest training-only disagreements, with population prior correction."""
    def __init__(self):
        self.memory=[None,None]
        self.counts=[0,0]

    def sample(self,frames,states):
        # Positive: only the observed packet agrees with the clean teacher.
        # Negative: only the PDV4 hypothesis agrees. Never replay clean controls.
        for j,label in enumerate((1,2)):
            x=frames[:72][states[:72,0]==label].detach()
            self.counts[j]+=len(x)
            if len(x):
                prev=self.memory[j]
                self.memory[j]=(x if prev is None else torch.cat((prev,x)))[-384:]
        if min(self.counts)<8:
            return None
        selected=[x[torch.randint(len(x),(8,),device=x.device)] for x in self.memory]
        labels=frames.new_tensor([1.]*8+[0.]*8)
        log_prior=float(np.log(self.counts[0]/self.counts[1]))
        return torch.cat(selected),labels,log_prior


def objective(out,targets,key):
    _,feat,reference,states,gain=targets
    cfg=config(key)
    ids=cfg["layers"]
    pred=out["features"][:,:,:,ids,:]
    real=feat[:,:,:,ids,:]
    ref=reference[:,:,ids,:]
    estimated_ref=out["reference"][:,:,ids,:]
    absolute=(1.-(pred*real).sum(-1)).mean()
    ref_loss=(1.-(ref*estimated_ref).sum(-1)).mean()
    d,truth=compare(pred),compare(real)
    geom=discrepancy(d,truth) if cfg["difference"] else absolute.new_zeros(())
    twin=discrepancy(motion(d),motion(truth)) if cfg["twin"] else absolute.new_zeros(())
    # Signed effect of changing the candidate with a shared clean reference.
    target=((truth*ref[:,None]).sum(-1)/(.025+truth.norm(dim=-1))).mean((2,3))
    projection=F.smooth_l1_loss(out["projection"].tanh(),target,beta=.025)
    benefit=last.distribution_loss(out["gain"],gain)
    changed=(states==1)|(states==2)
    event_loss=F.cross_entropy(out["events"].transpose(1,2),states,reduction="none")
    events=(event_loss*(1.+3.*changed.float())).mean()
    binary=F.binary_cross_entropy_with_logits(out["direction"],(states==1).float(),reduction="none")
    conditional=(binary*changed.float()).sum()/changed.sum().clamp_min(4)
    pristine=torch.arange(len(states),device=states.device)>=72
    preserve=F.binary_cross_entropy_with_logits(out["clean"],pristine.float(),pos_weight=gain.new_tensor(12.))
    loss=benefit+.35*events+.25*conditional+.1*preserve+.35*ref_loss+.3*absolute+.8*projection+.25*geom+.2*twin
    return loss,[benefit,events,conditional,preserve,ref_loss,absolute,geom,twin,projection]


def step(model,opt,reader,side,data,memory):
    if len(data[0])!=BATCH:
        raise ValueError("Incomplete paired batch")
    opt.zero_grad(set_to_none=True)
    targets=measure(model,reader,side,data)
    inputs,_,_,states,_=targets
    out=model.editor(inputs)
    loss,details=objective(out,targets,model.key)
    replay_loss=loss.new_zeros(())
    batch=memory.sample(inputs,states) if memory is not None else None
    count=0
    if batch is not None:
        samples,labels,prior=batch
        odds=model.editor(samples)["direction"][:,0]
        # Balanced sampling removes the class prior. Undo it for this loss only.
        replay_loss=F.binary_cross_entropy_with_logits(odds-prior,labels)
        loss=loss+.25*replay_loss
        count=len(labels)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.editor.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        vals=m.decision_values(out,model.key)
        stats=torch.stack([loss,*details,replay_loss,(states[:,:3]==1).float().mean(),
                           (states[:,:3]==2).float().mean(),(states[:72,0]==1).float().sum(),
                           (states[:72,0]==2).float().sum(),(vals[:,:,7].amax(1)>0).float().mean(),
                           loss.new_tensor(float(count)),norm])
        if not stats.isfinite().all():
            raise FloatingPointError("Nonfinite geometry loss")
    opt.step()
    return stats


def optimizer(model):
    return torch.optim.AdamW(model.editor.parameters(),lr=.00035,weight_decay=.001,fused=True)


def smoke(side):
    key=ARMS[-8]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    slot,single=next(batches(torch.Generator().manual_seed(SEED)))
    q=load_source(side,0)
    data=items(q,0,slot,single)
    y,a=data[:2]
    with torch.no_grad():
        torch.testing.assert_close(model.parent.parent(y[:8]),a[:8],rtol=.001,atol=.001)
        waves=model.parent.editor.synthesis(y[:8],a[:8])[0]
        assert torch.equal(waves[:,0],y[:8])
        inputs=model.encode(a[:8],waves)
        packed=model.frames(y[:8])
        probe=packed if side=="lora" else packed[:,0]
        torch.testing.assert_close(probe,project(y[:8]),rtol=1.e-4,atol=1.e-4)
        predicted=model.editor(inputs)
        assert predicted["features"].shape==(8,4,6 if side=="lora" else 1,4,160)
    values=step(model,optimizer(model),reader,side,data,ConflictReplay())
    if values[-1]<=0 or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid assessor derivatives")
    reader.close()
    with torch.no_grad():
        parts=model.proposals(y[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
        results,_=evaluate(model,group(key),y[:12],ref,exact,side)
        dense,_=original_evaluate(model,group(key),y[:12],ref,exact,side,selector=choose)
        for actual,expected in zip(results,dense,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(values[-1]),torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key)
    model.cuda()
    model.editor.train()
    ref,_,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    bank=[load_source(side,i) for i in range(SHARDS)]
    reader=FrozenReadout(side,ref)
    ids=torch.cat([q['ids'] for q in bank])
    scenes=torch.bincount(ids[:,3]).tolist()
    if (len(ids)!=21600 or ids[:,0].unique().numel()!=1200 or ids[:,0].min()<b.ROLES[side][0]
            or torch.bincount(ids[:,1]).tolist()!=[4320]*5 or scenes!=[2400,2400,4800,2400,2400,7200]):
        raise ValueError("Incomplete source coverage")
    opt=optimizer(model)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    memory=ConflictReplay() if config(key)['replay'] else None
    steps=0
    history=[]
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            for slot,single in batches(gen):
                data=items(bank[j],epoch,slot,single)
                values=step(model,opt,reader,side,data,memory)
                sched.step()
                steps+=1
                total+=values
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,values[0].item(),round(time.monotonic()-start,2),flush=True)
        history.append((total/600).tolist())
    reader.close()
    guard.end_reader(ref)
    if steps!=STEPS:
        raise ValueError("Incomplete policy training")
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    counts=dict(U=dict(packets=1200,unique=43200*EPOCHS,noise_pairs=21600*EPOCHS,
                       clean=1200*EPOCHS,corrupt=43200*EPOCHS,scenes=[2*i for i in scenes]),
                receiver_slots=torch.bincount(ids[:,1]).tolist(),sequence_targets=EPOCHS)
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        params=sum(p.numel() for p in model.parent.parameters())
        per=sum(p.numel() for p in model.editor.parameters())
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=params+per,trainable=per,pack_params=params+per,seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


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
