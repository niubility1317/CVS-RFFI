"""Fit candidate effects on fresh one-to-many U replays and held receiver folds."""
import sys
import time
import numpy as np
import torch
import bindings as b
import direction_student_run as directions
import noise_response_run as old
from action_value import (ARMS,SOURCES,ACTIONS,Proposals,Recovery,Value,
                          first,group,design,objective,utility,weights,choose)
from sample_field_run import paired_order
from sample_field import rms
from noise_response import energy
from fingerprint_preserve import margin
from frozen_guide_run import FrozenStudy
from risk_field_run import clip_folds
from fit import policy,export,load
from predict import decide
from motion_field_run import predict_group

RUN="20261218-phase1-iq-action-value-wisig-lora-m32-r98"
SHARDS=8
DRAW=2026123112
SEED=2026123113
UPDATES=4800


def metadata(side,key):
    lead=first(key)
    kind,rule=design(key)
    ref=directions.metadata(side,SOURCES[0])
    paths=[(b.RUNS/directions.RUN/side/k/"final.pt").as_posix() for k in SOURCES]
    return dict(side=side,stage=key,source=ref["source"],reader_seed=ref["reader_seed"],
                parent=ref["parent"],sources=paths,origin=lead,shared_prediction=lead,
                seed=SEED,draw_seed=DRAW,steps=UPDATES,epochs=6,batch=100,
                updates=UPDATES if key==lead else 0,teacher=True,f_updated=False,g_updated=True,
                labelled_identity_updates=False,student_to_g=False,U_label_reads=0,target_reads=0,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0,kind=kind,rule=rule,
                bank=(b.RUNS/RUN/side).as_posix())


def fresh(groups,mates,nl):
    fp=old.pool.ls.fp
    used=np.r_[fp.subset(nl,len(groups)),fp.draw_ids(groups,mates,nl,fp.OLD_DRAW).ravel(),
               fp.extra_ids(groups,mates,nl,fp.EXTRA).ravel(),fp.fresh(groups,mates,nl).ravel(),
               old.pool.ls.fresh(groups,mates,nl).ravel(),old.pool.fresh(groups,mates,nl).ravel(),
               old.fresh(groups,mates,nl).ravel()]
    free=np.arange(len(mates))<mates
    free[:nl]=False
    free[used]=False
    free[mates[used]]=False
    rng=np.random.default_rng(DRAW)
    ids=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),640,replace=False).reshape(SHARDS,80)
                  for g in np.unique(groups)],1)
    if (ids.shape!=(SHARDS,5,80) or np.intersect1d(ids,np.r_[used,mates[used]]).size
            or len(np.unique(ids))!=3200 or np.any(ids<nl)):
        raise ValueError("Non-independent action calibration")
    return ids


def assemble(side):
    lib=Proposals(b.N[side])
    for j,key in enumerate(SOURCES):
        dest=b.RUNS/directions.RUN/side/key
        cfg=b.read(dest/"frozen.json")
        if any(cfg[k]!=v for k,v in directions.metadata(side,key).items()):
            raise ValueError("Wrong source direction model")
        model=load(dest/"final.pt",directions.Recovery(key,b.N[side]))
        if j==0:
            lib.base=model.base
            lib.dsp=model.dsp
        else:
            for a,c in ((lib.base,model.base),(lib.dsp,model.dsp)):
                left,right=a.state_dict(),c.state_dict()
                if left.keys()!=right.keys() or any(not torch.equal(left[k],right[k]) for k in left):
                    raise ValueError("Different frozen prior or signal transform")
        lib.heads[j]=model.head
    return lib.eval().requires_grad_(False)


def classify(logits,label):
    # Never supervise on a true transmitter label. Compare with the same clean reference.
    bsize,acts,width=logits.shape
    gaps=margin(logits.flatten(0,1),label.repeat_interleave(acts)).view(bsize,acts)
    correct=logits.argmax(2)==label[:,None]
    fix=(~correct[:,:1]&correct[:,1:]).long()
    harm=(correct[:,:1]&~correct[:,1:]).long()
    delta=(gaps[:,1:]-gaps[:,:1]).tanh()
    return torch.stack((fix+2*harm,delta),2),correct[:,0]


@torch.no_grad()
def measure(lib,ref,exact,side,y,label):
    z,changes,x=lib(y)
    # Measure zero and each concrete candidate through the original readout.
    proposal=torch.cat((z[:,None],z[:,None]+changes),1)
    outputs=[b.forward(ref,exact(t),side)[0] for t in proposal.flatten(0,1).split(100)]
    logits=torch.cat(outputs).view(len(z),ACTIONS+1,-1)
    target,prior=classify(logits,label)
    if not all(t.isfinite().all() for t in (x,logits,target)):
        raise FloatingPointError("Invalid measured action")
    return x,target,prior,z,changes


@torch.no_grad()
def prepare(side,index,smoke=False):
    lib=assemble(side).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    rows=[]
    total=0
    for x,y,_,info,last in old.pool.source_batches(side,index,sampler=fresh,draw=DRAW):
        if int(info[0,2])==0:
            label=decide(ref,exact(x),side)
        obs,target,prior,z,moves=measure(lib,ref,exact,side,y,label)
        if smoke:
            model=Recovery(ARMS[0],b.N[side])
            model.library=lib
            model=model.eval().requires_grad_(False).cuda()
            scores=utility(model.head(obs),design(ARMS[0])[0])
            for key in group(ARMS[0]):
                result=choose(key,z,moves,scores)[0]
                model.key=key
                torch.testing.assert_close(model(y[:1]),result[:1],atol=8.e-4,rtol=5.e-4)
                if not b.forward(ref,exact(result),side)[0].isfinite().all():
                    raise ValueError("Invalid restored readout")
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        rows.append((obs.cpu(),target.cpu(),info.cpu(),prior.cpu()))
        total+=len(x)
        if total==len(x) or last:
            print("VALUE_BANK",side,index,total,flush=True)
    guard.end_reader(ref)
    if total!=10000:
        raise ValueError("Incomplete action calibration")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),
                        data=[torch.cat(v) for v in zip(*rows,strict=True)]),f)


def bank(side):
    banks=[]
    for i in range(SHARDS):
        q=torch.load(b.RUNS/RUN/side/f"shard{i}.pt",weights_only=True,map_location="cpu")
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong effect bank")
        banks.append(q["data"])
    info=torch.cat([d[2] for d in banks])
    left,right=[old.pool.coverage(side,t)["U"] for t in info.chunk(2)]
    if left!=right or len(info[:,0].unique())!=3200:
        raise ValueError("Inconsistent replay exposure")
    result={k:(v if k=="min_views" else [2*t for t in v] if isinstance(v,list) else 2*v)
            for k,v in left.items()}
    return banks,{"U":result}


@torch.no_grad()
def validate_effects(net,banks,kind):
    # For each calibration packet, use only the fold that excluded its whole source RX.
    rows=[]
    for x,target,info,prior in banks:
        scores=utility(net(x.cuda()),kind)
        held=scores[info[:,1].cuda(),torch.arange(len(info),device="cuda")]
        idx=weights(held[None],"best").cpu()
        outcome=(idx*target[:,:,0]).sum(1)
        gain=(target[:,:,0]==1).any(1)
        risk=(target[:,:,0]==2).any(1)
        rows.append(torch.stack((info[:,1],info[:,3],prior.long(),gain.long(),risk.long(),
                      idx.sum(1).long(),(outcome==1).long(),(outcome==2).long()),1))
    allrows=torch.cat(rows)
    result=[]
    for rx in range(5):
        for scene in range(-1,6):
            local=allrows[(allrows[:,0]==rx)&(allrows[:,1]==scene)]
            totals=local[:,2:].sum(0).tolist()
            result.append(dict(rx=rx,scene=scene,n=len(local),**dict(zip(
                ("prior","possible","at_risk","applied","fix","harm"),totals,strict=True))))
    return result


def fit(side,lead,*,seed=SEED,run_id=RUN,definition=metadata,suffix=""):
    banks,counts=bank(side)
    kind=design(lead)[0]
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=Value().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00001)
    n=0
    history=[]
    start=time.monotonic()
    for _ in range(6):
        losses=0.
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            x,t,info,_=banks[j]
            for ix in paired_order(info,gen):
                opt.zero_grad(set_to_none=True)
                loss,values=objective(net(x[ix].cuda()),t[ix].cuda(),info[ix,1].cuda(),kind)
                if not loss.isfinite():
                    raise FloatingPointError("Invalid utility")
                loss.backward()
                clip_folds(net)
                opt.step()
                sched.step()
                losses+=values
                n+=1
                if n in (1,10) or n%400==0:
                    print("FIT",side,lead+suffix,n,values.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((losses/800).tolist())
    if n!=UPDATES:
        raise ValueError("Incomplete benefit fitting")
    elapsed=time.monotonic()-start
    net.eval()
    diagnostics=validate_effects(net,banks,kind)
    peak=torch.cuda.max_memory_allocated()//2**20
    model=Recovery(lead,b.N[side])
    model.library=assemble(side)
    model.head=net.cpu()
    for rule in group(lead):
        key=rule+suffix
        dest=b.RUNS/run_id/side/key
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,key),history=history,
                  params=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in net.parameters()),
                  seconds=elapsed if rule==lead else 0.,peak_MiB=peak if rule==lead else 0))
        print("FROZEN",side,key,flush=True)
    b.save(b.RUNS/run_id/side/(lead+suffix)/"receiver.json",diagnostics)


@torch.no_grad()
def held_group(side,keys,folder,net,ref,exact,rules,*,selector=choose):
    src=b.source_parent(side)/"R0"
    clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    clean=clean/rms(clean)
    if len(clean)!=300:
        raise ValueError("Wrong held support")
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    views={k:{} for k in keys}
    for scene in b.VIEWS[1:]:
        arr=np.load(src/(scene+".npy"),allow_pickle=False,mmap_mode="r")
        if arr.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Wrong held source panel")
        observed={}
        for start in range(0,300,24):
            sl=slice(start,start+24)
            x=clean[sl]
            y,s=b.tensor(arr[sl,0]),b.tensor(arr[sl,1])
            z,actions,scores=net.proposals(y)
            label=decide(ref,exact(x),side)
            raw=decide(ref,exact(y),side)==label
            prior=decide(ref,exact(z),side)==label
            choices=dict(raw=y,anchor=net.library.base.base.unit.spectral.base(y),prior=z)
            for k,rule in zip(keys,rules,strict=True):
                choices[k]=selector(rule,z,actions,scores)[0]
            for k,result in choices.items():
                hits=decide(ref,exact(result),side)==label
                observed.setdefault(k,[]).append(old.orig.summarize_source(x,s,raw,result,hits,prior).cpu())
        result={}
        for k,parts in observed.items():
            err,rx,hits,fix,harm,up,down=torch.cat(parts).double().sum(0).tolist()
            result[k]=dict(agree=int(hits),nmse_x=err/300,mse_rx=rx/300,
                           recovered_agreement=int(fix),lost_agreement=int(harm),
                           fix_prior=int(up),harm_prior=int(down))
        for k in keys:
            views[k][scene]=dict(raw=result["raw"],anchor=result["anchor"],prior=result["prior"],full=result[k])
        print("SOURCE_VALUE",side,keys[0],scene,flush=True)
    guard.end_reader(ref)
    for k in keys:
        b.save(folder/k/"ablation.json",dict(n=300,views=views[k],metric="held source U agreement",
                ablation="anchor is TC1 and prior is SFD11"))


@torch.no_grad()
def evaluate(net,keys,y,ref,exact,side,*,selector=choose):
    z,actions,scores=net.proposals(y)
    raw=decide(ref,exact(y),side)
    outputs=[]
    audit=[]
    for key in keys:
        out,w=selector(key,z,actions,scores)
        if not (out.isfinite().all() and scores.isfinite().all()):
            raise FloatingPointError("Invalid action or utility")
        pred=decide(ref,exact(out),side)
        edit=(energy(out-y)/energy(y).clamp_min(1.e-12)).sqrt()
        ratio=(energy(out-z)/energy(z).clamp_min(1.e-12)).sqrt()
        outputs.append(np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32))
        audit.append(torch.cat((ratio[:,None],w),1))
    return outputs,audit


def stats(values):
    data=torch.cat(values)
    ratio,w=data[:,0],data[:,1:]
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                unchanged=int((w.sum(1)==0).sum()),reverse_mass=float(w[:,::4].sum()),
                mixed=int(((w>0).sum(1)>1).sum()),action_mass=w.double().sum(0).tolist())


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only the primary row may fit and predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=stats,held_evaluator=held_group)
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
