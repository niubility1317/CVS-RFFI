"""Matched four-epoch training of continuous IQ corrections from same-side source pairs."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import complex_wave as m
import dynamic_replay_run as replay
import packet_diversity_run as fixed
import edit_risk_run as risk
from complex_wave import ARMS,Recovery,choose,config,first,group,N,rms
from dynamic_replay_run import old,stored,branch
from band_space_data import alignment
from fingerprint_preserve import FrozenReadout,margin,SEQ
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from fit import export,policy
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate

RUN="20261219-phase1-iq-complex-wave-wisig-lora-m48-r141"
SHARDS=8
EPOCHS=4
SEED=2026123601
REDRAW=2026123611
BATCH=74
STEPS=EPOCHS*SHARDS*75
FIELDS=("loss","wave","identity","preservation","stable_feature","instant_feature","physics",
        "noise","control","relative_total","relative_spectral","relative_local","fix","harm","grad")
evaluate=partial(risk.evaluate,selector=m.select,actions=N)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    base=replay.metadata(side,"DYN0")
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,redraw=REDRAW,draw_seed=base["draw_seed"],reader_seed=base["reader_seed"],
                parent="PDV4",sources=base["sources"],packets=1200,bank=(b.RUNS/RUN/side).as_posix(),
                epochs=EPOCHS,steps=STEPS,updates=STEPS if key==first(key) else 0,batch=BATCH,
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False,
                paired=True,choices=N+1,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=branch(side,fixed,"PDV0")
    model.parent.key="PDV4"
    return model


def seq_read(reader,projection,x):
    logits,_,features,*_=reader(projection(x))
    return logits,F.normalize(features[:,:,SEQ],dim=-1)


def draw_seed(index,epoch):
    if not 0<=index<SHARDS or not 0<=epoch<EPOCHS:
        raise ValueError("Invalid waveform slot")
    return REDRAW+SHARDS*epoch+index


def energy(z):
    return z.abs().square().mean(-1)


def draw(parent,reader,project,signal,scale,gen):
    y=signal+scale*torch.randn(signal.shape,device=signal.device,dtype=signal.dtype,generator=gen)
    a=parent(y)
    logits,seq=seq_read(reader,project,a)
    return y,a,logits,seq


def support(logits,labels):
    shape=logits.shape[:-1]
    expanded=labels.expand(shape).reshape(-1)
    return (2.*margin(logits.flatten(0,-2),expanded)).sigmoid().reshape(shape)


def centers(seq,probs,quiet_seq,quiet_prob):
    if seq.shape[:2]!=(EPOCHS,2) or probs.shape!=seq.shape[:3]:
        raise ValueError("Expected two ordered halves of the same packet channels")
    # Each half is supervised by the opposite half only, plus the exact noiseless path.
    center=.5*(seq.mean(0).flip(0)+quiet_seq[None])
    trust=.5*(probs.mean(0).flip(0)+quiet_prob[None])
    return center,trust


@torch.no_grad()
def prepare(side,index):
    model=assemble(side,ARMS[0]).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    batch=32 if side=="lora" else 192
    ids,s,scale,quiet,guide=replay.channels(side,index,model,reader,exact,batch)
    # Recover the original clean IQ ordered by the same physical source IDs.
    clean=[]
    for x,_,_,info in replay.exposures(side,index):
        if int(info[0,2])==36:
            clean.append((info[:,0],x))
    positions,x=[torch.cat(t) for t in zip(*clean,strict=True)]
    perm=positions.argsort()
    x=x[perm]
    if not torch.equal(positions[perm].cpu(),ids[::18,0]):
        raise ValueError("Wrong paired clean packet")
    teacher=guide[0][::18]
    pristine=F.normalize(guide[2][::18,:,0],dim=-1)
    clean_anchor=torch.cat([model.parent(q) for q in x.split(batch)])
    def readout(w):
        values=[seq_read(reader,project,t) for t in w.split(batch)]
        return [torch.cat(v) for v in zip(*values,strict=True)]
    clean_log,clean_seq=readout(clean_anchor)
    quiet_log,quiet_seq=readout(quiet)
    labels=teacher.argmax(1).repeat_interleave(18)
    records=[]
    print("CHANNELS",side,index,len(ids),flush=True)
    for epoch in range(EPOCHS):
        gen=torch.Generator(device="cuda").manual_seed(draw_seed(index,epoch))
        samples=[]
        for i in range(0,len(s),batch):
            sl=slice(i,i+batch)
            for _ in range(2):
                values=draw(model.parent,reader,project,s[sl],scale[sl],gen)
                samples.append([t.cpu() for t in values])
        pair=[torch.stack((torch.cat(v[::2]),torch.cat(v[1::2]))) for v in zip(*samples,strict=True)]
        if not all(t.isfinite().all() for t in pair) or torch.equal(pair[0][0],pair[0][1]):
            raise ValueError("Invalid noise twins")
        records.append(pair)
        print("REDRAW",side,index,epoch+1,len(records)*5400,flush=True)
    reader.close()
    guard.end_reader(ref)
    seq=torch.stack([v[3] for v in records])
    prob=support(torch.stack([v[2] for v in records]),labels.cpu())
    center,confidence=centers(seq,prob,quiet_seq.cpu(),support(quiet_log,labels).cpu())
    clean_data=[t.cpu() for t in (x,teacher,pristine,clean_anchor,clean_log,clean_seq)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(meta=metadata(side,ARMS[0]),index=index,ids=ids,clean=clean_data,signal=s.cpu(),
                        quiet=quiet.cpu(),center=center,confidence=confidence,epochs=records),f)


def load_source(side,index):
    p=b.RUNS/RUN/side/f"shard{index}.pt"
    q=torch.load(str(p),map_location="cpu",weights_only=True,mmap=True)
    if (q["index"]!=index or q["meta"]!=metadata(side,ARMS[0])
            or not torch.equal(q["ids"],replay.source(side,index)[1]) or len(q["epochs"])!=EPOCHS):
        raise ValueError("Mismatched waveform bank or receiver")
    return q


def batches(gen):
    channel=torch.randperm(2700,generator=gen).view(75,36)
    clean=torch.randperm(150,generator=gen).view(75,2)
    return zip(channel,clean,strict=True)


def items(q,epoch,slot,single):
    x,teacher,pristine,anchor,clean_log,clean_seq=q["clean"]
    y,a,base,seq=q["epochs"][epoch]
    def paired(v,last):
        return torch.cat((v[:,slot].flatten(0,1),last[single])).cuda()
    def shared(v,last):
        return torch.cat((v[slot],v[slot],last[single])).cuda()
    p=torch.cat((slot//18,slot//18,single))
    return (paired(y,x),paired(a,anchor),shared(q["signal"],x),shared(q["quiet"],anchor),
            x[p].cuda(),teacher[p].cuda(),pristine[p].cuda(),paired(base,clean_log),paired(seq,clean_seq),
            paired(q["center"],clean_seq),paired(q["confidence"],torch.ones(len(x))))


def normalized_target(side,wave,a):
    return alignment(side,a,wave/rms(wave)*rms(a))


def objective(side,key,net,reader,project,data):
    y,a,s,quiet,x,teacher,clean,prior,reference,center,reliability=data
    cfg=config(key)
    scale=rms(a)
    target=normalized_target(side,x,a)
    edits,decision,stationary,instant,level=net(y,a)
    change=edits.sum(1)
    z=a+change
    original=energy((a-target)/scale)
    size=energy(edits/scale[:,None])
    total=energy(change/scale)
    wave=((energy((z-target)/scale)-original)/(original+.02)+8*total+size.sum(1)).mean()
    # Stable and current predicted feature changes are per-packet. Supervision is never fed to G.
    common=(clean-center).mean(1)
    local=(center-reference).mean(1)
    slow=F.smooth_l1_loss(stationary,common*8.)
    fast=F.smooth_l1_loss(instant,local*8.)
    reference_wave=normalized_target(side,quiet,a)
    clean_gap=(reference_wave-target)/scale
    noise_gap=(a-reference_wave)/scale
    def movement(gap,v):
        base=energy(gap)
        return (energy(gap+v/scale)-base)/(base+.02)
    physics=(movement(clean_gap,edits[:,0])+movement(noise_gap,edits[:,1])).mean()
    exact_level=(replay.blocks(y-s)/(replay.blocks(s)+1.e-6)).log1p().clamp_max(5.)
    noise=F.smooth_l1_loss(level,exact_level)
    with torch.set_grad_enabled(cfg["identity"]):
        logits,updated=seq_read(reader,project,z)
        before=1.-(reference*clean).sum(2).mean(1)
        after=1.-(updated*clean).sum(2).mean(1)
        seq=(after-before)/(before.clamp_min(0.)+.03)
        label=teacher.argmax(1)
        gap=margin(prior,label)
        now=margin(logits,label)
        confidence=teacher.softmax(1).amax(1)
        reward=(now-gap).tanh()*torch.exp(-gap.relu()/2.)
        harm=(gap>=0)*(-.01-now+gap).relu()/(1.+gap.abs())
        trust=.15+.85*reliability if cfg["preserve"] else 1.
        identity=(confidence*trust*(.35*seq-.12*reward+.3*harm)).mean()
        source=prior.argmax(1)
        safe=margin(prior,source)
        erosion=(safe-margin(logits,source)-.01).relu()/(1.+safe)
        protect=(erosion*(.25+.75*(source==label).float())).mean()
    # A detached controller predicts the sign of the actual full-wave edit.
    hit=logits.detach().argmax(1)==label
    base=prior.argmax(1)==label
    fix=hit&~base
    hurt=~hit&base
    soft=((2.*now.detach()).sigmoid()-(2.*gap).sigmoid())
    delta=.5*(soft+fix.float()-hurt.float())
    mass=torch.stack((1.-delta.abs(),delta.relu(),(-delta).relu()),1)
    control=-(mass*decision.log_softmax(1)).sum(1).mean()
    loss=wave+control+cfg["identity"]*identity+cfg["preserve"]*.6*protect
    loss=loss+cfg["distill"]*(slow+fast)+cfg["simulation"]*(.25*physics+.05*noise)
    stats=torch.stack((loss,wave,identity,protect,slow,fast,physics,noise,control,total.sqrt().mean(),
                       size[:,0].sqrt().mean(),size[:,1].sqrt().mean(),fix.float().mean(),hurt.float().mean()))
    return loss,stats.detach()


def accumulate(side,key,net,reader,project,data):
    n=len(data[0])
    idx=torch.arange(n,device=data[0].device)
    # The teacher and student have no cross-example statistics.
    batch=24 if side=="lora" else 74
    record=data[0].real.new_zeros(len(FIELDS)-1)
    for group_ids in idx.split(batch):
        loss,stats0=objective(side,key,net,reader,project,[v[group_ids] for v in data])
        weight=len(group_ids)/n
        (loss*weight).backward()
        record+=weight*stats0
    return record


def smoke(side):
    key=ARMS[20]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    with torch.no_grad():
        ids,s,scale,quiet,guide=replay.channels(side,0,model,reader,exact,32 if side=="lora" else 192)
        chunks=[]
        source=[]
        for x0,_,_,meta in replay.exposures(side,0):
            if int(meta[0,2])==36:
                source.append((meta[:,0],x0))
        keys,x=[torch.cat(q) for q in zip(*source,strict=True)]
        x=x[keys.argsort()]
        clean_log,clean_feat=seq_read(reader,exact,x[:2])
        quiet_log,quiet_feat=seq_read(reader,project,quiet[:36])
        gen=torch.Generator(device="cuda").manual_seed(draw_seed(0,0))
        for _ in range(2):
            chunks.append(draw(model.parent,reader,project,s[:36],scale[:36],gen))
        a=model.parent(x[:2])
        logits,features=seq_read(reader,project,a)
        def join(i,v):
            return torch.cat((chunks[0][i],chunks[1][i],v))
        def triple(u,v):
            return torch.cat((u,u,v))
        data=(join(0,x[:2]),join(1,a),triple(s[:36],x[:2]),triple(quiet[:36],a),
              torch.cat((x[:2].repeat_interleave(18,0).repeat(2,1),x[:2])),
              triple(guide[0][:36],clean_log),
              triple(F.normalize(guide[2][:36,:,0],dim=-1),clean_feat),
              join(2,logits),join(3,features),triple(quiet_feat,features),
              triple(support(quiet_log,guide[0][:36].argmax(1)),torch.ones(2,device="cuda")))
        y=data[0]
        torch.testing.assert_close(model(y[:8]),data[1][:8],rtol=.001,atol=.001)
    net=model.editor.train()
    values=accumulate(side,key,net,reader,project,data)
    norms=[float(torch.nn.utils.clip_grad_norm_(p.parameters(),1.,error_if_nonfinite=True))
           for p in (net.taps,net.mixer,net.stationary,net.innovation,net.guard)]
    if min(norms)<=0 or not values.isfinite().all() or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid training derivatives")
    torch.optim.AdamW(net.parameters(),lr=.0003).step()
    reader.close()
    with torch.inference_mode():
        model.eval()
        parts=model.proposals(y[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
    # SincNet checks tensor versions when the reader first builds its filters.
    with torch.no_grad():
        results,_=evaluate(model,group(key),y[:12],ref,exact,side)
        dense,_=original_evaluate(model,group(key),y[:12],ref,exact,side,selector=choose)
        for actual,expected in zip(results,dense,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,norms,torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.editor.train().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    bank=[load_source(side,i) for i in range(SHARDS)]
    ids=torch.cat([q['ids'] for q in bank])
    scenes=torch.bincount(ids[:,3]).tolist()
    if (len(ids)!=21600 or ids[:,0].unique().numel()!=1200 or ids[:,0].min()<b.ROLES[side][0]
            or torch.bincount(ids[:,1]).tolist()!=[4320]*5 or scenes!=[2400,2400,4800,2400,2400,7200]):
        raise ValueError("Incomplete source coverage")
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    steps=0
    history=[]
    core=[p for k,p in net.named_parameters() if not k.startswith('guard.')]
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            for slot,single in batches(gen):
                data=items(bank[j],epoch,slot,single)
                opt.zero_grad(set_to_none=True)
                values=accumulate(side,key,net,reader,project,data)
                norm=torch.nn.utils.clip_grad_norm_(core,1.,error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(net.guard.parameters(),1.,error_if_nonfinite=True)
                if not values.isfinite().all():
                    raise FloatingPointError("Invalid continuous correction loss")
                opt.step()
                sched.step()
                steps+=1
                total+=torch.cat((values,norm.reshape(1)))
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,values.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/(SHARDS*75)).tolist())
    reader.close()
    guard.end_reader(ref)
    if steps!=STEPS:
        raise ValueError("Incomplete training")
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    counts=dict(U=dict(packets=1200,unique=43200*EPOCHS,noise_pairs=21600*EPOCHS,
                       clean=1200*EPOCHS,corrupt=43200*EPOCHS,scenes=[2*i for i in scenes]),
                receiver_slots=torch.bincount(ids[:,1]).tolist(),sequence_targets=EPOCHS)
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               seconds=seconds,peak_MiB=peak))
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
