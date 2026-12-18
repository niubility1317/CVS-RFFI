"""Read strictly paired source bursts and train on measured branch interventions."""
import sys
import time
import torch
from torch.nn import functional as F
import numpy as np

import bindings as b
import coordinate_fusion_run as cf
import local_step_run as ls
import motion_field_run as mt
from branch_impact import (ARMS,COUNT,Library,Impact,Recovery,first,group,features,
                           compact,decision,blend,loss_function)
from action_surface_run import energy,load_order,load_trace,training_bank,extra_bank,read_hard,SHARDS
from coordinate_fusion import SPECTRAL
from export_unified_g import native_model
from fingerprint_preserve import FrozenReadout,margin,SEQ,PA,TF,RESPONSE,JOINT
from frozen_guide_run import FrozenStudy
from fit import policy,export
from iq_inverse import power
from local_step import effects,analysis
from predict import decide
from risk_field_run import clip_folds

RUN="20261217-phase1-iq-branch-impact-wisig-lora-m26-r87"
DRAW=2026122701
SEED=2026122702
UPDATES=2400


def metadata(side,key):
    lead=first(key)
    base=cf.metadata(side,"CFX1")
    models=[(b.RUNS/cf.RUN/side/f"CFX{j}"/"final.pt").as_posix() for j in (1,5,9,13)]
    return dict(base,stage=key,steps=UPDATES if key!=ARMS[-1] else 0,
                seed=SEED,draw_seed=DRAW,origin=lead,shared_prediction=lead,
                spectral_rule=list(SPECTRAL),sources=models,bank=(b.RUNS/RUN/side).as_posix(),
                teacher=key!=ARMS[-1],g_updated=key!=ARMS[-1],
                updates=UPDATES if key==lead else 0,batch=100,epochs=6,
                objective=ARMS.index(lead)//3 if key!=ARMS[-1] else -1)


def build(side,suffix="",upstream=cf.RUN):
    model=Library(b.N[side])
    for j in range(4):
        key=f"CFX{4*j+1}"
        m=native_model(side,key+suffix,b.RUNS/upstream)
        if j==0:
            model.unit=m
            state=m.state_dict()
        else:
            if any(not torch.equal(v,state[k]) for k,v in m.state_dict().items() if not k.startswith("rank.")):
                raise ValueError("Nonidentical upstream TC1, editors or local policies")
            model.others[j-1]=m.rank
    return model.eval().requires_grad_(False)


def fresh(groups,mates,nl):
    fp=ls.fp
    occupied=np.r_[fp.subset(nl,len(groups)),fp.draw_ids(groups,mates,nl,fp.OLD_DRAW).ravel(),
                   fp.extra_ids(groups,mates,nl,fp.EXTRA).ravel(),fp.fresh(groups,mates,nl).ravel(),
                   ls.fresh(groups,mates,nl).ravel()]
    free=np.arange(len(mates))<mates
    free[:nl]=False
    free[occupied]=False
    free[mates[occupied]]=False
    rng=np.random.default_rng(DRAW)
    ids=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),320,replace=False).reshape(4,80)
                  for g in np.unique(groups)],1)
    if ids.shape!=(4,5,80) or np.intersect1d(ids,occupied).size or np.any(ids<nl):
        raise ValueError("Wrong source partition")
    return ids


def intervention(reader,clean,logits,joint,em):
    # Exact additive decomposition of the original default head input.
    # Insertion in TC1 and removal from the candidate use the same clean pseudo-reference.
    bsz=logits.size(0)
    n=logits.size(1)-1
    ref=clean[0]
    lab=ref.argmax(1)
    labels=lab[:,None].expand(-1,n).reshape(-1)
    ma=margin(logits[:,0],lab)[:,None]
    mc=margin(logits[:,1:].flatten(0,1),labels).reshape(bsz,n)
    def classify(h):
        score=reader.r.classify_features(h.reshape(-1,h.size(-1)))
        return margin(score,labels).reshape(bsz,n)
    results=[]
    for k in (SEQ,PA,TF,RESPONSE):
        vec=em[:,:,:,k]
        delta=(vec[:,1:]-vec[:,:1]).mean(2)
        insert=classify(joint[:,:1]+delta)-ma
        remove=mc-classify(joint[:,1:]-delta)
        distance=(1-F.cosine_similarity(vec,clean[2][:,None,:,k],dim=-1)).mean(2).clamp_min(0)
        improvement=(distance[:,:1]-distance[:,1:])/(distance[:,:1]+distance[:,1:]+.02)
        results.append(torch.stack((insert.tanh(),remove.tanh(),improvement),2))
    return torch.stack(results,2)*ref.softmax(1).amax(1)[:,None,None,None]


def records(reader,exact,current,signal,teacher,pool,smoke):
    z,candidates=pool(current)
    x=features(current,z,candidates)
    waves=torch.cat((z[:,None],candidates),1)
    outputs=[reader(exact(t))[:3] for t in waves.flatten(0,1).split(48)]
    logits,h,em=[torch.cat(v).reshape(len(z),COUNT+1,*v[0].shape[1:]) for v in zip(*outputs,strict=True)]
    if smoke:
        torch.testing.assert_close(h,em[:,:,:,JOINT].mean(2),rtol=3.e-5,atol=1.e-5)
        total=em[:,:,:,SEQ]+em[:,:,:,PA]+em[:,:,:,TF]+em[:,:,:,RESPONSE]
        torch.testing.assert_close(total.mean(2),h,rtol=3.e-5,atol=1.e-5)
        actual=reader.r.classify_features(h.flatten(0,1)).reshape_as(logits)
        torch.testing.assert_close(actual,logits,rtol=3.e-5,atol=1.e-5)
    branch=intervention(reader,teacher,logits,h,em)
    gain=effects(logits,teacher[0]).flatten(1,2)[...,1]
    values=compact(power(analysis(torch.stack((current-signal,signal),1))).mean(-1))
    noise=values[:,0]/(values.sum(1)+1.e-8)
    if not all(t.isfinite().all() for t in (gain,branch,noise,x)):
        raise FloatingPointError("Invalid paired intervention")
    hit=logits.argmax(2)==teacher[0].argmax(1,True)
    return x,gain,branch,noise,hit,z,candidates


def check_real(side,pool,ref,exact,current,record,suffix="",upstream=cf.RUN):
    x,gain,branch,noise,_,z,candidates=record
    for key in ARMS[::3]:
        if key==ARMS[-1]:
            continue
        with torch.enable_grad():
            head=Impact().cuda()
            loss=loss_function(key,head(x),gain,branch,noise,torch.arange(len(x),device=x.device)%5)
            loss.backward()
            if clip_folds(head).min()<=0:
                raise ValueError("Missing active fold")
    net=Recovery(ARMS[9],b.N[side])
    net.base=pool
    net.head=head
    net=net.cuda().eval().requires_grad_(False)
    scores=head(x)[0]
    for key in group("BIP9"):
        net.key=key
        result=blend(z,candidates,decision(key,scores))
        torch.testing.assert_close(result,net(current),rtol=2.e-5,atol=1.e-5)
        torch.testing.assert_close(result[:1],net(current[:1]),rtol=5.e-4,atol=1.e-4)
        if not b.forward(ref,exact(result),side)[0].isfinite().all():
            raise ValueError("Invalid readout")
    controls=torch.stack([native_model(side,"CFX"+str(i)+suffix,b.RUNS/upstream).cuda()(current)
                          for i in (1,5,9,13)]).mean(0)
    torch.testing.assert_close(controls,candidates[:,-1],rtol=3.e-5,atol=2.e-5)


def source_batches(side,index,*,sampler=fresh,draw=DRAW):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    selected=sampler(groups,mates,nl)[index]
    per_rx=selected.shape[1]
    ids=selected.flatten()
    trace=load_trace(side,len(bank))
    hard,htags=read_hard(side,src,len(bank))
    gen=torch.Generator(device="cuda").manual_seed(draw+index+1)
    chunk=10 if side=="lora" else 40
    if per_rx%chunk:
        chunk=per_rx
    for start in range(0,len(ids),chunk):
        pos=ids[start:start+chunk]
        x=b.tensor(bank[pos,0])
        seq=torch.tensor(pos.tolist(),device="cuda",dtype=torch.long)
        for k in range(19):
            if k<12:
                slot,kind=divmod(k,2)
                values=bank[pos,1+2*kind:3+2*kind] if slot==0 else extra[pos,slot-1,kind]
                marks=trace[pos,slot,kind,:,11:13]
            elif k<18:
                values=hard[pos,k-12]
                marks=htags[pos,k-12,:,11:13]
            if k==18:
                obs=[(24,x)]
                s=x
            else:
                y,s=b.tensor(values[:,0]),b.tensor(values[:,1])
                tags=torch.frombuffer(bytearray(marks.tobytes()),dtype=torch.float32).reshape(marks.shape).cuda()
                torch.testing.assert_close(torch.stack((energy(s),energy(y-s)),2),tags,rtol=2.e-5,atol=2.e-6)
                obs=[(k,y)]
                if k<6:
                    eps=torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)
                    obs.append((18+k,s+eps*power(y-s).mean(1,True).sqrt()))
            if k<12:
                scene=torch.tensor(((levels[pos]+slot)%3+3*kind).tolist(),device=x.device)
            else:
                scene=torch.full_like(seq,-1 if k==18 else (2 if k<14 else 5))
            for code,current in obs:
                info=torch.stack((seq,torch.full_like(seq,start//per_rx),torch.full_like(seq,code),scene),1)
                yield x,current,s,info,len(obs)==1 and code==24


@torch.no_grad()
def prepare(side,index,smoke=False,*,suffix="",upstream=cf.RUN,run_id=RUN,definition=metadata):
    pool=build(side,suffix,upstream).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    out=[]
    for x,current,s,info,last in source_batches(side,index):
        if len(out)%25==0:
            teacher=reader(exact(x))
        record=records(reader,exact,current,s,teacher,pool,smoke)
        if smoke:
            check_real(side,pool,ref,exact,current,record,suffix,upstream)
            reader.close()
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        out.append([v.cpu() for v in (*record[:5],info)])
        if last:
            print("IMPACT_BANK",side,index,len(out)*len(x)//25,len(out)*len(x),flush=True)
    reader.close()
    guard.end_reader(ref)
    data=[torch.cat(v) for v in zip(*out,strict=True)]
    if len(data[-1])!=10000:
        raise ValueError("Partial source shard")
    with (b.RUNS/run_id/side/f"shard{suffix}{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=definition(side,ARMS[0]+suffix),data=data),f)


def coverage(side,info):
    ids,rx,code,scene=info.unbind(1)
    if (len(info)!=40000 or len(ids.unique())!=1600 or ids.min()<b.ROLES[side][0]
            or code.min()<0 or code.max()>24 or len((25*ids+code).unique())!=40000
            or torch.bincount(rx).tolist()!=[8000]*5):
        raise ValueError("Wrong physical packet count, role or duplicate observation")
    scenes=torch.bincount(scene+1).tolist()
    if scenes!=[1600*q for q in (1,3,3,5,3,3,7)]:
        raise ValueError("Incorrect hard-setting repetition")
    return {"U":dict(packets=1600,corrupt=38400*6,clean=1600*6,unique=38400,
                     min_views=24,scenes=[v*6 for v in scenes[1:]],new_unique=9600,noise_twins=9600*6)}


def bank(side,*,suffix="",run_id=RUN,definition=metadata):
    data=[]
    for i in range(SHARDS):
        q=torch.load(str(b.RUNS/run_id/side/f"shard{suffix}{i}.pt"),map_location="cpu",weights_only=True,mmap=True)
        if q["meta"]!=definition(side,ARMS[0]+suffix) or q["index"]!=i:
            raise ValueError("Wrong impact contract")
        data.append(q["data"])
    x,gain,branch,noise,hit,info=[torch.cat(v) for v in zip(*data,strict=True)]
    return x.cuda(),gain.cuda(),branch.cuda(),noise.cuda(),hit.cuda(),info.cuda(),coverage(side,info)


@torch.no_grad()
def held_receiver(net,x,gain,branch,hit,info):
    # Each source observation is scored by the head excluding its calibration receiver.
    qs=[]
    for batch,r in zip(x.split(128),info[:,1].split(128),strict=True):
        pred,aux,_=net(batch)
        rows=torch.arange(len(r),device=r.device)
        qs.append((pred[r,rows],aux[r,rows]))
    score,estimate=[torch.cat(t) for t in zip(*qs,strict=True)]
    true=F.pad(gain,(1,0))
    pred=F.pad(score,(1,0))
    best=pred.argmax(1)
    rows=torch.arange(len(best),device=best.device)
    results={}
    for name,m in (("all",info[:,3]>=0),("low_suburban",info[:,3]==2),("low_urban",info[:,3]==5),
                   ("clean",info[:,3]==-1)):
        use=best[m]
        ref=hit[m,0]
        chosen=hit[rows,best][m]
        optimal=true[m].amax(1)
        actual=true[rows,best][m]
        useful=optimal>.05
        support=(branch[m].abs()>.05)
        good=((estimate[m]*branch[m]>0)&support).sum((0,1))
        results[name]=dict(n=int(m.sum()),possible=int(((~ref)&hit[m].any(1)).sum()),
              fixed=int(((~ref)&chosen).sum()),lost=int((ref&(~chosen)).sum()),
              anchor=int(ref.sum()),prior=int(hit[m,-1].sum()),chosen=int(chosen.sum()),
              changed=int((use!=0).sum()),available=int(useful.sum()),
              matched=int((useful&((actual-optimal).abs()<1.e-6)).sum()),
              mean_gain=float(actual.mean()),oracle_gain=float(optimal.mean()),
              sign_count=support.sum((0,1)).tolist(),sign_correct=good.tolist())
    return results


def fit(side,lead,*,suffix="",upstream=cf.RUN,run_id=RUN,definition=metadata,seed=SEED):
    x,gain,branch,noise,hit,info,counts=bank(side,suffix=suffix,run_id=run_id,definition=definition)
    rx=info[:,1]
    torch.manual_seed(seed)
    net=Impact().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00005)
    groups=[(rx==i).nonzero().flatten() for i in range(5)]
    history=[]
    step=0
    start=time.monotonic()
    for _ in range(6):
        order=torch.stack([q[torch.randperm(len(q),device="cuda")] for q in groups],1)
        total=0.
        for part in order.split(20):
            ix=part.flatten()
            opt.zero_grad(set_to_none=True)
            loss=loss_function(lead,net(x[ix]),gain[ix],branch[ix],noise[ix],rx[ix])
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite branch risk")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            total+=loss.detach()
            step+=1
            if step in (1,10) or step%200==0:
                print("FIT",side,lead,step,UPDATES,float(loss),round(time.monotonic()-start,2),flush=True)
        history.append(float(total/400))
    if step!=UPDATES:
        raise ValueError("Incomplete updates")
    elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    b.save(b.RUNS/run_id/side/(lead+suffix)/"receiver.json",held_receiver(net,x,gain,branch,hit,info))
    model=Recovery(lead,b.N[side])
    model.base=build(side,suffix,upstream)
    model.head=net.cpu()
    for k in group(lead):
        dest=b.RUNS/run_id/side/(k+suffix)
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,k+suffix),history=history if k!=ARMS[-1] else [],
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in net.parameters()) if k!=ARMS[-1] else 0,
               peak_MiB=peak if k==lead else 0,seconds=elapsed if k==lead else 0.))
        print("FROZEN",side,k,lead,flush=True)


def evaluate(net,keys,y,ref,exact,side):
    z,candidates=net.base(y)
    score=net.head(features(y,z,candidates))[0]
    outputs=[]
    audit=[]
    raw=decide(ref,exact(y),side)
    for key in keys:
        w=decision(key,score)
        result=blend(z,candidates,w)
        if not result.isfinite().all():
            raise FloatingPointError("Nonfinite restoration")
        pred=decide(ref,exact(result),side)
        edit=(power(result-y).mean(1)/power(y).mean(1).clamp_min(1.e-18)).sqrt()
        relative=(power(result-z).mean(1)/power(z).mean(1).clamp_min(1.e-12)).sqrt()
        changed=(power(result-candidates[:,-1]).mean(1)/power(z).mean(1).clamp_min(1.e-12)).sqrt()
        audit.append(torch.stack((1.-w[:,0],w[:,-1],relative,changed,(w>1.e-5).sum(1).float()),1))
        outputs.append(np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32))
    return outputs,audit


def stats(values):
    weight,prior,ratio,delta,count=torch.cat(values).unbind(1)
    return dict(n=len(weight),active=int((weight>0).sum()),weight=float(weight.mean()),
                prior=float(prior.mean()),changed=int((delta>1.e-6).sum()),
                mixed=int((count>1).sum()),median=float(ratio.median()),
                p95=float(torch.quantile(ratio,.95)),above=int((ratio>.012).sum()))


def predict(side,lead):
    mt.predict_group(side,group(lead),b.RUNS/RUN/side,metadata,group(lead),Recovery,
                     evaluator=evaluate,summarize=stats)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only group leads own fitting and prediction")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict(side,key)
    else:
        raise ValueError("Invalid stage or score location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
