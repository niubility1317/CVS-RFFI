"""Learn the consequences of actual candidate waveforms without a probability multiplier."""
import sys
import time
from functools import partial
import torch
import bindings as b
import action_value_run as old
import multi_direction_run as multi
from step_choice import (ARMS,SOURCES,ACTIONS,Library,Recovery,Utility,first,group,config,
                         select,choose,objective,combine_features,av,risk)
from sample_field_run import paired_order
from risk_field_run import clip_folds
from frozen_guide_run import FrozenStudy
from fit import policy,export,load
from predict import decide
from motion_field_run import predict_group

RUN="20261218-phase1-iq-step-choice-wisig-lora-m64-r105"
SHARDS=old.SHARDS


def metadata(side,key):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    m=old.metadata(side,"AVP14")
    del m["kind"]
    paths=[(b.RUNS/multi.RUN/side/k/"final.pt").as_posix() for k in SOURCES]
    ref=(b.RUNS/old.RUN/side/"AVP14"/"final.pt").as_posix()
    return dict(m,stage=key,origin=first(key),shared_prediction=first(key),**config(key),
                sources=[*m["sources"],*paths,ref],bank=(b.RUNS/RUN/side).as_posix(),
                original_bank=m["bank"],updates=old.UPDATES if key==first(key) else 0)


def confirm(a,c):
    x,y=a.state_dict(),c.state_dict()
    if x.keys()!=y.keys() or any(not torch.equal(x[k],y[k]) for k in x):
        raise ValueError("Different frozen parent, direction library or signal transform")


def assemble(side):
    lib=Library(b.N[side])
    lib.original=old.assemble(side)
    for j,key in enumerate(SOURCES):
        dest=b.RUNS/multi.RUN/side/key
        meta=b.read(dest/"frozen.json")
        if any(meta[k]!=v for k,v in multi.metadata(side,key).items()):
            raise ValueError("Wrong MDR training data or head")
        net=load(dest/"final.pt",multi.Recovery(key,b.N[side]))
        confirm(net.base,lib.base)
        confirm(net.dsp,lib.original.dsp)
        lib.directions[j]=net.head
    folder=b.RUNS/old.RUN/side/"AVP14"
    cfg=b.read(folder/"frozen.json")
    if any(cfg[k]!=v for k,v in old.metadata(side,"AVP14").items()):
        raise ValueError("Wrong incumbent source or weight")
    prior=load(folder/"final.pt",av.Recovery("AVP14",b.N[side]))
    confirm(prior.library,lib.original)
    return lib.eval().requires_grad_(False),prior.head.eval().requires_grad_(False)


def legacy(side,i):
    path=b.RUNS/old.RUN/side/f"shard{i}.pt"
    q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
    if q["index"]!=i or q["meta"]!=old.metadata(side,old.ARMS[0]):
        raise ValueError("Legacy observations do not match this dataset")
    return q["data"]


def check_input(x,info,saved):
    if not torch.equal(info.cpu(),saved):
        raise ValueError("Source ID or noise ordering mismatch")
    if x.shape[-1]!=av.FEATURES or x.shape[1]!=20:
        raise ValueError("Legacy feature geometry")


@torch.no_grad()
def prepare(side,index,smoke=False):
    lib,incumbent=assemble(side)
    lib=lib.cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    old_x,old_t,stored,old_prior=legacy(side,index)
    rows=[]
    pos=0
    for x,y,_,info,last in old.old.pool.source_batches(side,index,sampler=old.fresh,draw=old.DRAW):
        sl=slice(pos,pos+len(x))
        check_input(old_x[sl],info,stored[sl])
        if int(info[0,2])==0:
            label=decide(ref,exact(x),side)
        z=lib.base.baseline(y)
        (m1,x1),(m2,x2)=lib.extensions(y,z)
        waves=torch.cat((z[:,None],z[:,None]+m1,z[:,None]+m2),1)
        logits=torch.cat([b.forward(ref,exact(u),side)[0] for u in waves.flatten(0,1).split(100)])
        target,prior=old.classify(logits.view(len(y),41,-1),label)
        if not torch.equal(prior.cpu(),old_prior[sl]):
            raise ValueError("Prior disagreement differs from the original source calibration")
        if not all(t.isfinite().all() for t in (x1,x2,logits,target)):
            raise FloatingPointError("Nonfinite candidate response")
        if smoke:
            net=Recovery(ARMS[0],b.N[side])
            net.library=lib
            net.incumbent=incumbent
            net=net.cuda().eval().requires_grad_(False)
            base,moves,xall=lib(y)
            torch.testing.assert_close(xall,combine_features(old_x[sl].cuda(),x1,x2),atol=.001,rtol=.001)
            torch.testing.assert_close(base,z)
            torch.testing.assert_close(moves[:,20:],torch.cat((m1,m2),1))
            z0,a0=base[:5],moves[:5]
            for k in (ARMS[0],ARMS[-8]):
                net.head=Utility(k).eval().requires_grad_(False).cuda()
                parts=net.proposals(y[:5])
                for rule in group(k):
                    net.key=rule
                    out=choose(rule,*parts)[0]
                    torch.testing.assert_close(out,choose(rule,z0,a0,parts[2])[0],atol=.001,rtol=.001)
                    if not b.forward(ref,exact(out),side)[0].isfinite().all():
                        raise ValueError("Nonfinite frozen readout")
                torch.testing.assert_close(net(y[:1]),out[:1],atol=.001,rtol=.001)
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        rows.append((x1.cpu(),x2.cpu(),target.cpu(),label.cpu()))
        pos+=len(y)
        if pos==len(y) or last:
            print("STEP_BANK",side,index,pos,flush=True)
    guard.end_reader(ref)
    if pos!=10000:
        raise ValueError("Missing source measurements")
    x1,x2,t,labels=[torch.cat(a) for a in zip(*rows,strict=True)]
    data=(combine_features(old_x,x1,x2),torch.cat((old_t,t),1),stored,old_prior,labels)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=data),f)


def bank(side):
    banks=[]
    for i in range(SHARDS):
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong intervention shard")
        banks.append(q["data"])
    info=torch.cat([d[2] for d in banks])
    left,right=[old.old.pool.coverage(side,t)["U"] for t in info.chunk(2)]
    if left!=right or len(info[:,0].unique())!=3200:
        raise ValueError("Inconsistent replay exposure")
    result={k:(v if k=="min_views" else [2*t for t in v] if isinstance(v,list) else 2*v)
            for k,v in left.items()}
    return banks,{"U":result}


@torch.no_grad()
def validate_effects(net,incumbent,banks,lead):
    # Each packet uses only the scoring fold that excluded its source receiver.
    rows=[]
    keys=group(lead)
    for x,t,info,prior,_ in banks:
        for j in range(0,len(x),200):
            sl=slice(j,j+200)
            a=x[sl].cuda()
            held=info[sl,1].cuda()
            idx=torch.arange(len(a),device="cuda")
            fix,harm=risk.probabilities(net(a)[held,idx],net.factor)
            values=fix-harm
            baseline=av.utility(incumbent(a[:,:20,:av.FEATURES]),"twins")[held,idx]
            scores=torch.cat((values,baseline),1)[None]
            event=t[sl,:,0].cuda()
            old_possible=(event[:,:20]==1).any(1)
            novel=(event[:,20:]==1).any(1)&~old_possible
            hit=[]
            for k in keys:
                w=choose(k,a.new_zeros((len(a),1)),a.new_zeros((len(a),ACTIONS,1)),scores)[1]
                applied=(w*event).sum(1)
                good=applied==1
                hit.extend((w.sum(1)>0,good,applied==2,good&novel))
            rows.append(torch.stack((held,info[sl,3].cuda(),prior[sl].cuda(),old_possible,novel,*hit),1).cpu())
    obs=torch.cat(rows)
    result=[]
    for rx in range(5):
        for level in range(-1,6):
            local=obs[(obs[:,0]==rx)&(obs[:,1]==level)]
            pr,old,nv,*stats=local[:,2:].sum(0).tolist()
            for i,k in enumerate(keys):
                active,fix,harm,new=stats[4*i:4*i+4]
                result.append(dict(arm=k,rx=rx,scene=level,n=len(local),prior=pr,old=old,novel=nv,
                                   active=active,fix=fix,harm=harm,new_fix=new))
    return result


def fit(side,lead,*,loss_fn=objective,run_id=RUN,definition=metadata,outputs=None):
    banks,counts=bank(side)
    cfg=config(lead)
    torch.manual_seed(old.SEED)
    gen=torch.Generator().manual_seed(old.SEED)
    net=Utility(lead).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,old.UPDATES,eta_min=.00001)
    steps=0
    history=[]
    start=time.monotonic()
    for _ in range(6):
        totals=0.
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            x,t,info,prior,label=banks[j]
            for ix in paired_order(info,gen):
                opt.zero_grad(set_to_none=True)
                loss,parts=loss_fn(net(x[ix].cuda()),t[ix].cuda(),prior[ix].cuda(),
                                     info[ix,1].cuda(),label[ix].cuda(),cfg)
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite risk objective")
                loss.backward()
                clip_folds(net)
                opt.step()
                sched.step()
                totals+=parts
                steps+=1
                if steps in (1,10) or steps%400==0:
                    print("FIT",side,lead,steps,parts.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((totals/800).tolist())
    if steps!=old.UPDATES:
        raise ValueError("Wrong step budget")
    secs=time.monotonic()-start
    lib,incumbent=assemble(side)
    stats=validate_effects(net.eval(),incumbent.cuda(),banks,lead)
    peak=torch.cuda.max_memory_allocated()//2**20
    model=Recovery(lead,b.N[side])
    model.library=lib
    model.incumbent=incumbent.cpu()
    model.head=net.cpu()
    keys=group(lead) if outputs is None else outputs
    names=dict(zip(group(lead),keys,strict=True))
    for row in stats:
        row["arm"]=names[row["arm"]]
    for key in keys:
        dest=b.RUNS/run_id/side/key
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,key),history=history,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               seconds=secs if key==keys[0] else 0.,peak_MiB=peak if key==keys[0] else 0))
        print("FROZEN",side,key,flush=True)
    b.save(b.RUNS/run_id/side/keys[0]/"receiver.json",stats)


def stats(values):
    data=torch.cat(values)
    ratio,w=data[:,0],data[:,1:]
    idx=torch.arange(ACTIONS)
    rev=(idx<20)&(idx%4==0)|(idx>=20)&(idx%5==0)
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                unchanged=int((w.sum(1)==0).sum()),reverse_mass=float(w[:,rev].sum()),
                action_mass=w.double().sum(0).tolist())


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Not an owner")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=partial(old.evaluate,selector=choose),summarize=stats,
                      held_evaluator=partial(old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
