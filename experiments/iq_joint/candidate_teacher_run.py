"""Matched teacher ablation on six fixed R144 generators. The reader acts only as a training target."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import candidate_teacher as m
import native_pair_run as last
import complex_wave_run as previous
import edit_risk_run as risk
from candidate_teacher import ARMS,Recovery,choose,first,group,N,generator
from margin_components_run import old,stored,replay,microbatches
from fingerprint_preserve import FrozenReadout,SEQ,TF,PA,RESPONSE
from complex_wave_run import load_source,items,batches,support
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,load,policy

RUN="20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145"
SHARDS=8
EPOCHS=4
SEED=2026123901
BATCH=74
STEPS=2400
FIELDS=("loss","direct","events","identity","margin","posterior","cross","clean",
        "gain","predicted","fix","harm","positive","positive_events","grad")
evaluate=partial(risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    lead=generator(key)
    parent=last.metadata(side,lead)
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,redraw=parent["redraw"],draw_seed=parent["draw_seed"],
                reader_seed=parent["reader_seed"],parent="PDV4",generator=lead,
                sources=parent["sources"]+[(b.RUNS/last.RUN/side/lead/"final.pt").as_posix()],
                packets=1200,bank=parent["bank"],epochs=EPOCHS,steps=STEPS,
                updates=STEPS if key==first(key) else 0,policy_updates=STEPS,batch=BATCH,
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False,
                generator_updated=False,paired=True,choices=N+1,rule=m.RULES[ARMS.index(key)%8],distilled=ARMS.index(key)%8>=2)


def assemble(side,key):
    lead=generator(key)
    path=b.RUNS/last.RUN/side/lead
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in last.metadata(side,lead).items()):
        raise ValueError("Mismatched frozen generator or source contract")
    base=load(path/"final.pt",last.Recovery(lead,b.N[side]))
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],base)


def counterpart(v,pairs):
    if pairs<=0 or len(v)<pairs*2 or len(v)>pairs*2+2:
        raise ValueError("Paired noise halves and up to two clean controls required")
    return torch.cat((v[pairs:2*pairs],v[:pairs],v[2*pairs:]))


def labels(logits,teacher,reliability,pairs):
    # logits are native predictions on: anchor, literal IQ, native, detail.
    base=logits[:,0]
    proposed=logits[:,1:]
    gain,flips,soft,initial,correct=last.route_labels(base,proposed,teacher,reliability)
    states=2*initial.long()[:,None]+correct.long()
    top=logits.topk(2,dim=-1).values
    margins=((top[:,:,0]-top[:,:,1])*.25).tanh()
    other=counterpart(logits.softmax(-1).mean(1),pairs)
    current=logits.argmax(2)
    support_other=other.gather(1,current)
    alternative=support_other[:,1:]-support_other[:,:1]
    cross=counterpart(.5*(flips+soft),pairs)
    clean=torch.arange(len(logits),device=logits.device)>=2*pairs
    return gain,states,margins,alternative,cross,clean


@torch.no_grad()
def measure(model,reader,project,side,data,pairs):
    y,a,_,_,_,teacher,_,_,_,_,reliable=data
    waves=model.parent.editor.synthesis(y,a)[0]
    source=torch.cat((a[:,None],waves),1).flatten(0,1)
    logits=[]
    features=[]
    for chunk in source.split(64 if side=="lora" else 256):
        pred,_,branches,*_=reader(project(chunk))
        features.append(F.normalize(branches[:,:,[SEQ,TF,PA,RESPONSE]].mean(1),dim=-1))
        logits.append(pred)
    logits=torch.cat(logits).reshape(len(y),4,-1)
    f=torch.cat(features).reshape(len(y),4,4,160)
    return model.encode(a,waves),f,labels(logits,teacher,reliable,pairs)


def objective(output,features,targets,distill):
    gain,states,margins,other,cross,clean=targets
    # Keep correction and harm equally weighted, emphasize the rarer changes.
    weight=1.+3.*((states==1)|(states==2)).float()
    event_loss=F.cross_entropy(output["events"].transpose(1,2),states,reduction="none")
    events=(weight*event_loss).mean()
    direct=last.distribution_loss(output["gain"],gain)
    loss=direct+.35*events
    zero=loss.new_zeros(())
    identity=gap=vote=transfer=preserve=zero
    if distill:
        identity=(1.-(output["features"]*features).sum(-1)).mean()
        gap=F.smooth_l1_loss(output["margin"],margins,beta=.1)
        # The other-noise teachers never use the same draw. Leave clean controls
        # out of both paired losses, only their cleanliness and anchor matter.
        vote=last.distribution_loss(output["other"][~clean],other[~clean])
        transfer=last.distribution_loss(output["cross"][~clean],cross[~clean])
        preserve=F.binary_cross_entropy_with_logits(output["clean"],clean.float(),
                         pos_weight=loss.new_tensor(12.))
        loss=loss+.3*identity+.25*gap+.5*(vote+transfer)+.1*preserve
    with torch.no_grad():
        predicted=m.sign(output["gain"])
        stats=torch.stack((loss,direct,events,identity,gap,vote,transfer,preserve,
                    gain.mean(),predicted.mean(),(states==1).float().mean(),(states==2).float().mean(),
                    (predicted>0).float().mean(),(m.improvement(output["events"])>0).float().mean()))
    return loss,stats


def step(model,opt,reader,project,side,data):
    if len(data[0])!=BATCH:
        raise ValueError("Wrong paired batch size")
    opt.zero_grad(set_to_none=True)
    totals=torch.zeros((2,len(FIELDS)-1),device=data[0].device)
    for idx,pairs in microbatches(side,data[0].device):
        inputs,features,targets=measure(model,reader,project,side,[t[idx] for t in data],pairs)
        for i,net in enumerate(model.editor):
            loss,stats0=objective(net(inputs),features,targets,i==1)
            # Each clean sample occurs only in the last microbatch.
            ratio=len(idx)/BATCH
            (loss*ratio).backward()
            totals[i]+=stats0*ratio
    norms=torch.stack([torch.nn.utils.clip_grad_norm_(p.parameters(),1.,error_if_nonfinite=True)
                       for p in model.editor])
    values=torch.cat((totals,norms[:,None]),1)
    if not values.isfinite().all():
        raise FloatingPointError("Nonfinite assessor loss")
    opt.step()
    return values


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
        base,student=[f(inputs) for f in model.editor]
        for k in base:
            torch.testing.assert_close(base[k],student[k])
    values=step(model,optimizer(model),reader,project,side,data)
    if values[:,-1].min()<=0 or any(p.grad is not None for p in model.parent.parameters()):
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
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,values[:,-1].tolist(),torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key)
    model.cuda()
    model.editor.train()
    ref,_,project=b.get_reader(side)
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
    steps=0
    history=[]
    for epoch in range(EPOCHS):
        total=torch.zeros((2,len(FIELDS)),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            for slot,single in batches(gen):
                data=items(bank[j],epoch,slot,single)
                values=step(model,opt,reader,project,side,data)
                sched.step()
                steps+=1
                total+=values
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,values[:,0].tolist(),round(time.monotonic()-start,2),flush=True)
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
    for i,k in enumerate(group(key)):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        params=sum(p.numel() for p in model.parent.parameters())
        per=sum(p.numel() for p in model.editor[0].parameters())
        b.save(dest/"frozen.json",dict(metadata(side,k),history=[t[int(i>=2)] for t in history],fields=FIELDS,
               params=params+per,trainable=per,pack_params=params+2*per,seconds=seconds,peak_MiB=peak))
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
