"""Cross-scene identity references and separate risks for the two edit signs."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import reference_trust as m
import margin_transfer_run as old
from reference_trust import ARMS,Recovery,config,first,group,choose,FOLDS,N,BOOST
from margin_transfer_run import SHARDS,EPOCHS,SEED,STEPS,BATCH,FIELDS,batches,paired_indices
from frozen_guide_run import FrozenStudy
from fingerprint_preserve import FrozenReadout
from risk_field_run import clip_folds
from motion_field_run import predict_group
from fit import export,load,policy
from native_detail_run import evaluate as original_evaluate
from common_repair_run import held_group

RUN="20261219-phase1-iq-reference-trust-wisig-lora-m32-r136"
evaluate=partial(old.old.evaluate,selector=m.select,actions=N)
stats=partial(old.old.stats,actions=N)


def metadata(side,key):
    base=old.metadata(side,"MTR12")
    return dict(base,stage=key,origin=first(key),shared_prediction=first(key),
                updates=STEPS if key==first(key) else 0,reference_bank=(b.RUNS/RUN/side).as_posix(),
                **config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    root=b.RUNS/old.frozen.RUN/side/"FPE12"
    meta=b.read(root/"frozen.json")
    if any(meta[k]!=v for k,v in old.frozen.metadata(side,"FPE12").items()):
        raise ValueError("Wrong generator contract")
    if meta["updates"]!=2280 or any(meta[t] for t in ("U_label_reads","target_reads","f_updated")):
        raise ValueError("Invalid generator")
    load(root/"final.pt",model.experts).eval().requires_grad_(False)
    return model


def measured(side,index):
    path=b.RUNS/old.RUN/side/f"shard{index}.pt"
    q=torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
    if q["index"]!=index or q["meta"]!=old.metadata(side,"MTR0"):
        raise ValueError("Different reference bank or receiver")
    return q["data"]


def consensus(info,teacher,noisy,quiet):
    # Group by physical packet and average each scene first. A query cannot vote for itself.
    ids,rx,code,scene=info.unbind(1)
    order=(ids*37+code).argsort().reshape(-1,37)
    noisy_idx=order[:,:36]
    group=scene[noisy_idx]
    member=F.one_hot(group,6).to(noisy.dtype)
    counts=member.sum(1)
    if (counts==0).any():
        raise ValueError("Missing source scene")
    views=.5*(noisy[noisy_idx].softmax(-1)+quiet[noisy_idx].softmax(-1))
    votes=torch.bmm(member.transpose(1,2),views)/counts[:,:,None]
    omit=torch.cat((torch.eye(6,device=votes.device),votes.new_zeros(1,6)))
    weights=1.-omit
    weights=weights/weights.sum(1,True)
    reference=weights[scene[order]]
    cross=torch.bmm(reference,votes)
    clean=teacher[order[:,36]].softmax(-1)[:,None].expand_as(cross)
    mixed=.5*(clean+cross)
    label=clean.argmax(2,True)
    confidence=mixed.gather(2,label).squeeze(2)
    hard=F.one_hot(label.squeeze(2),teacher.shape[1]).float()
    def flat(t):
        return t.flatten(0,1)[order.flatten().argsort()]
    return flat(hard),flat(mixed),flat(confidence),flat(cross)


def response_targets(logits,q,geometry,split):
    # Integrate the potential gain and damage over a categorical reference distribution.
    # Every replacement is evaluated against the same reference as the baseline.
    pred=logits.argmax(2)
    base=pred[:,:1]
    changed=pred[:,1:]!=base
    p=q.gather(1,pred)
    fix=changed*p[:,1:]
    harm=changed*p[:,:1]
    events=torch.stack(((1.-fix-harm).clamp_min(0.),fix,harm),2)
    winner=F.one_hot(pred,logits.shape[-1]).bool()
    pools=(winner[:,1::2],winner[:,2::2]) if split else (winner[:,1:],)
    groups=[]
    for candidates in pools:
        classes=candidates.any(1)
        rescue=(q*(classes&~winner[:,0])).sum(1)
        damage=p[:,0]*(~(candidates&winner[:,:1]).any(-1)).any(1)
        all_bad=damage*(~(classes&winner[:,0]).any(1))
        groups.append(torch.stack(((1.-rescue-damage).clamp_min(0.),rescue,damage-all_bad,all_bad),1))
    top=logits.topk(2,2).values
    gaps=logits-torch.where(winner,top[:,:,1:2],top[:,:,:1])
    delta=gaps[:,1:]-gaps[:,:1]
    prob=(2.*gaps).sigmoid()
    soft=prob[:,1:]-prob[:,:1]
    dense=torch.stack(((delta.tanh()*q[:,None]).sum(2),(soft*q[:,None]).sum(2),geometry),2)
    return events,torch.stack(groups,1),dense


@torch.no_grad()
def replay(side,index,net,reader,exact,*,limit=False):
    data=measured(side,index)
    info=data[-1]
    left,right,single=paired_indices(info)
    records=[]
    count=0
    for x,y,s,meta in old.exposures(side,index):
        cut=slice(count,count+len(y))
        if not torch.equal(info[cut],meta.cpu()):
            raise ValueError("Changed source waveform or channel index")
        a,forward,_=net.experts.proposals(y)
        edits=m.prev.signed(forward)
        waves=torch.cat((a[:,None],a[:,None]+edits),1)
        pred=torch.cat([reader(exact(u))[0] for u in waves.flatten(0,1).split(70)])
        logits=pred.reshape(len(y),N+1,-1)
        code=int(meta[0,2])
        if code==0:
            clean=reader(exact(x))[0]
        if code<18:
            stable,_=m.prev.render_pair(*net.experts.parent.proposals(s))
            quiet=reader(exact(stable))[0]
        else:
            quiet=torch.zeros_like(clean)
        records.append((logits.cpu(),clean.cpu(),quiet.cpu()))
        count+=len(y)
        if count==len(y) or count%1110==0:
            print("REFERENCE",side,index,count,flush=True)
        if limit:
            return logits,clean,quiet,y
    if count!=len(info):
        raise ValueError("Incomplete reference replay")
    logits,teacher,quiet=[torch.cat(t) for t in zip(*records,strict=True)]
    quiet[right]=quiet[left]
    if not all(v.isfinite().all() for v in (logits,teacher,quiet)):
        raise FloatingPointError("Invalid frozen logits")
    hard,mixed,confidence,cross=consensus(info,teacher,logits[:,0],quiet)
    original=data[2]
    events,_,dense=response_targets(logits,hard,original[:,:,3],False)
    if not torch.equal(events.argmax(2),original[:,:,0].long()):
        raise ValueError("Replay disagrees with stored exact identity events")
    torch.testing.assert_close(dense[:,:,:2],original[:,:,1:3],atol=1.e-5,rtol=1.e-5)
    torch.testing.assert_close(mixed[left],mixed[right])
    return logits,mixed,confidence,cross,hard,info


def prepare(side,index):
    model=assemble(side,ARMS[0]).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    records=replay(side,index,model,reader,exact)
    reader.close()
    guard.end_reader(ref)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=records),f)

def bank(side,key):
    (x,d,original,level,rx,_),groups,counts=old.bank(side)
    cfg=config(key)
    records=[]
    for i in range(SHARDS):
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Reference bank mismatch")
        if not torch.equal(q["data"][-1],measured(side,i)[-1]):
            raise ValueError("Wrong paired source order")
        records.append(q["data"])
    logits,mixed,confidence,cross,hard,info=[torch.cat(v) for v in zip(*records,strict=True)]
    q=mixed if cfg["reference"]=="mixture" else hard
    weight=.1+.9*confidence if cfg["reference"]=="reweight" else torch.ones_like(confidence)
    events,status,dense=response_targets(logits,q,original[:,:,3].cpu(),cfg["split_sign"])
    left,right,_=groups
    mate=torch.arange(len(info))
    mate[left],mate[right]=right,left
    active=info[:,2]<36
    agree=cross.argmax(1)==hard.argmax(1)
    changed=mixed.argmax(1)!=hard.argmax(1)
    counts["reference"]=dict(n=int(active.sum()),confidence=float(confidence[active].mean()),
        weight=float(weight[active].mean()),cross_disagree=int((~agree&active).sum()),
        mixed_change=int((changed&active).sum()),below_half=int(((confidence<.5)&active).sum()),
        expected_status=status[active].sum(0).tolist(),
        by_scene=[dict(n=int((info[:,3]==j).sum()),disagree=int((~agree&(info[:,3]==j)).sum()),
                       mixed_change=int((changed&(info[:,3]==j)).sum()),
                       confidence=float(confidence[info[:,3]==j].mean())) for j in range(6)])
    return (x,d,events.cuda(),status.cuda(),dense.cuda(),level,rx,dense[mate,:,1].cuda(),weight.cuda()),groups,counts,original


def objective(output,events,status,dense,level,rx,mate,weight,cfg):
    local,state=output
    logits,noise=m.status_logits(state,cfg["split_sign"])
    allowed=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    def reduce(t,weights=None):
        mask=allowed*weight[None]
        if weights is None:
            return (t.flatten(2).mean(2)*mask).sum(1)/mask.sum(1).clamp_min(1.e-6)
        # Average over packet and sign, conditioned on the corresponding event.
        w=mask[:,:,None]*weights[None]
        return (t*w).sum((1,2))/w.sum((1,2)).clamp_min(1.e-6)
    def weighted_ce(pred,target):
        boost=torch.full_like(target,BOOST)
        boost[...,0]=1.
        return reduce(-(pred.log_softmax(-1)*(target*boost)[None]).sum(-1))
    outcome=weighted_ce(local[...,:3],events)
    kind=weighted_ce(logits,status)
    conditional=0.
    for event in (1,2):
        prob=status[:,:,event]
        # Each action's mass is a subset of the opportunity or partial-damage mass.
        # When all actions in the family harm, remove the already modelled fatal mass.
        mass=events[:,:,event].reshape(len(rx),-1,status.size(1))
        if event==2:
            mass=mass-status[:,None,:,3]
        labels=(mass/prob[:,None].clamp_min(1.e-8)).clamp(0.,1.)
        pred=local[...,5+event].reshape(FOLDS,len(rx),-1,status.size(1))
        ce=F.binary_cross_entropy_with_logits(pred,labels[None].expand_as(pred),reduction="none")
        conditional=conditional+reduce(ce.mean(2),prob)
    pred=local[...,3:6].tanh()
    error=(pred-dense[None]).square()
    margin=reduce(error[...,0]+2.*error[...,1])
    def differences(x):
        return x.unsqueeze(-1)-x.unsqueeze(-2)
    rank=reduce((differences(pred[...,0])-differences(dense[None,:,:,0])).square())
    geometry=reduce(error[...,2])
    soft=dense[:,:,1]
    target=torch.stack(((soft+mate)/2,(soft-mate)/2),2)
    twins=reduce((local[...,8:10].tanh()-target[None]).square())
    # Simulator observations are exact, including when the clean identity is uncertain.
    noise_loss=(allowed*(noise-level[None]).square().mean(2)).sum(1)/allowed.sum(1).clamp_min(1)
    loss=outcome+margin+.5*rank+geometry+.3*kind+.4*conditional+2.*twins+.1*noise_loss
    stats=torch.stack((loss,outcome,margin,rank,geometry,kind,conditional,twins,noise_loss))
    return loss.sum(),stats.detach().mean(1)


def smoke(side):
    key=ARMS[12]
    model=assemble(side,key).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    logits,clean,quiet,y=replay(side,0,model,reader,exact,limit=True)
    reader.close()
    x,d,orig,level,info=measured(side,0)
    n=len(y)
    cfg=config(key)
    with torch.inference_mode():
        parts=model.proposals(y)
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],atol=.001,rtol=.001)
    q=.5*(clean.softmax(1)+quiet.softmax(1))
    events,status,dense=response_targets(logits,q,orig[:n,:,3].cuda(),True)
    peer=old.paired_indices(info)[0]
    mate=old.paired_indices(info)[1]
    other=torch.arange(len(info))
    other[peer]=mate
    loss,stats0=objective(model.risk(x[:n].cuda(),d[:n].cuda()),events,status,dense,
                            level[:n].cuda(),info[:n,1].cuda(),orig[other[:n],:,2].cuda(),
                            torch.ones(n,device=y.device),cfg)
    loss.backward()
    norms=clip_folds(model.risk)
    if norms.max()<=0 or not stats0.isfinite().all() or any(p.grad is not None for p in model.experts.parameters()):
        raise ValueError("Invalid generator or policy gradients")
    torch.optim.AdamW(model.risk.parameters(),lr=.0005).step()
    results,_=evaluate(model,group(key),y,ref,exact,side)
    ordinary,_=original_evaluate(model,group(key),y,ref,exact,side,selector=choose)
    for actual,expected in zip(results,ordinary,strict=True):
        np.testing.assert_allclose(actual,expected,rtol=.00001,atol=.00001)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,stats0.tolist(),flush=True)


@torch.no_grad()
def diagnostics(net,values,key):
    x,d,t,rx=values
    rows={k:[] for k in group(key)}
    for start in range(0,len(x),512):
        cut=slice(start,start+512)
        scores=m.prediction(net(x[cut],d[cut]),config(key))
        held=scores[rx[cut],torch.arange(len(scores[0]),device=x.device)]
        for k in group(key):
            # One withheld head per source receiver. No fold dispersion is available here.
            idx=m.select(k,held[None])
            events=t[cut,:,0].gather(1,(idx-1).clamp_min(0)[:,None]).flatten()
            rows[k].append(torch.stack((rx[cut],idx,events*(idx>0)),1).cpu())
    summary={}
    for k,parts in rows.items():
        rx,idx,event=torch.cat(parts).unbind(1)
        summary[k]=[dict(n=int((rx==i).sum()),active=int(((idx>0)&(rx==i)).sum()),
                         fix=int(((event==1)&(rx==i)).sum()),harm=int(((event==2)&(rx==i)).sum()))
                    for i in range(FOLDS)]
    return summary


def fit(side,key):
    start=time.monotonic()
    values,groups,counts,original=bank(side,key)
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.risk.train().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    gen=torch.Generator().manual_seed(SEED)
    history=[]
    step=0
    for _ in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for idx in batches(groups,gen).cuda():
            x,d,events,status,dense,level,rx,mate,weight=[v[idx] for v in values]
            opt.zero_grad(set_to_none=True)
            loss,record=objective(net(x,d),events,status,dense,level,rx,mate,weight,config(key))
            if not record.isfinite().all():
                raise FloatingPointError("Invalid risk training")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            step+=1
            total+=record
            if step in (1,10) or step%300==0:
                print("FIT",side,key,step,record.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/150).tolist())
    counts["held_head"]=diagnostics(net.eval(),(values[0],values[1],original,values[6]),key)
    if step!=STEPS:
        raise ValueError("Incomplete training")
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    seconds=time.monotonic()-start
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
        return prepare(side,int(stage[-1]))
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
