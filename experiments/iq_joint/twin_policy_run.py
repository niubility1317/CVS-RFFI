"""Train a paired utility network with explicit clean-class false-alarm accounting."""
import sys
import time
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import joint_response_run as old
import twin_policy as m
from twin_policy import ARMS,Recovery,first,group,config,choose
from joint_response_run import SEED,DRAW,EPOCHS,STEPS,SHARDS
from frozen_guide_run import FrozenStudy
from fingerprint_preserve import FrozenReadout,margin
from motion_field_run import predict_group
from risk_field_run import clip_folds
from fit import policy,export

RUN="20261218-phase1-iq-twin-policy-wisig-lora-m64-r123"
REDRAW=DRAW+1000003
FIELDS=(*old.FIELDS,"common","residual","policy_value","shortfall")
evaluate=partial(old.native.fixed.evaluate,selector=choose)


def metadata(side,key):
    spec=old.metadata(side,old.ARMS[0])
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                updates=STEPS if key==first(key) else 0,batch=148,
                bank=(b.RUNS/RUN/side).as_posix(),redraw=REDRAW,actions=m.N,
                class_source="same-side frozen clean decision",**config(key))


def assemble(side,key):
    original=old.assemble(side,old.ARMS[0])
    new=Recovery(key,b.N[side])
    new.parent=original.parent
    new.natural=original.natural
    new.hard=original.hard
    return new.eval().requires_grad_(False)


def batches(side,index,*,sampler=old.fresh):
    gen=torch.Generator(device="cuda").manual_seed(REDRAW+index)
    pool=old.upstream.pool
    for x,y,s,info,_ in pool.source_batches(side,index,sampler=sampler,draw=DRAW):
        code=int(info[0,2])
        if code==24:
            info=info.clone()
            info[:,2]=36
        yield x,y,s,info
        if 6<=code<18:
            # The first six realizations already have same-channel redraws upstream.
            scale=(y-s).abs().square().mean(1,True).sqrt()
            redraw=s+scale*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)
            twin=info.clone()
            twin[:,2]+=18
            yield x,redraw,s,twin


def effects(reader,exact,clean,signals):
    idx=torch.arange(len(signals),device=signals.device).repeat_interleave(m.N)
    y=clean[0].argmax(1)
    rows=[]
    for waves,g in zip(signals.flatten(0,1).split(96),idx.split(96),strict=True):
        logits,_,h,_,_=reader(exact(waves))
        pred=logits.argmax(1)
        hit=(pred==y[g]).float()
        sim=F.cosine_similarity(h,clean[2][g],dim=3).mean(1)
        rows.append(torch.cat((hit[:,None],margin(logits,y[g])[:,None],sim,pred[:,None].float()),1))
    values=torch.cat(rows).reshape(len(signals),m.N,10)
    return values[:,:,:9].contiguous(),values[:,:,9].long(),y


@torch.no_grad()
def prepare(side,index,smoke=False):
    model=assemble(side,ARMS[0]).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    records=[]
    n=0
    for x,y,s,info in batches(side,index):
        if int(info[0,2])==0:
            clean=reader(exact(x))
        z,(atoms,w,control),ctx=model.prepare(y)
        actual=m.joint.render(z,atoms,w)
        obs,pred,groups=effects(reader,exact,clean,actual)
        quiet=m.joint.local.nd.transplant(s,z)[0][:,m.joint.local.BASIS:]-z[:,None]
        stable=effects(reader,exact,clean,m.joint.render(z,quiet,w))[0][:,:,:2].contiguous()
        if not all(q.isfinite().all() for q in (obs,stable,ctx)):
            raise FloatingPointError("Nonfinite paired effect")
        if smoke:
            reader.close()
            orig=m.joint.local.Recovery("SIR1",b.N[side])
            orig.parent=model.parent
            orig.head=model.natural
            restored=actual[torch.arange(len(y),device=y.device),control]
            torch.testing.assert_close(restored,orig(y),atol=.0001,rtol=.0001)
            length=(actual-z[:,None]).norm(dim=2)
            for j in (0,1):
                start=m.joint.N+j*len(m.TIME)
                torch.testing.assert_close(length[:,m.TIME],length[:,start:start+len(m.TIME)],
                                           rtol=.001,atol=.0001)
            parts=model.proposals(y)
            for key in group(ARMS[0]):
                model.key=key
                with torch.inference_mode():
                    torch.testing.assert_close(model(y[:1]),choose(key,*parts)[0][:1],
                                               atol=.001,rtol=.001)
            results,_=evaluate(model,group(ARMS[0]),y,ref,exact,side)
            if len(results)!=8 or any(v.shape!=(len(y),3) for v in results):
                raise ValueError("Incomplete twin predictions")
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        records.append([v.cpu() for v in (ctx,obs,info,stable,control,groups,pred)])
        n+=len(x)
        if n==len(x) or n%1110==0:
            print("TWIN_BANK",side,index,n,flush=True)
    reader.close()
    guard.end_reader(ref)
    if n!=5550:
        raise ValueError("Incomplete twin measurement")
    data=[torch.cat(seq) for seq in zip(*records,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=data),f)


def order(info,gen):
    ids,rx,code,scene=info.unbind(1)
    batches=torch.empty(150,148,dtype=torch.long)
    for r in range(5):
        def ordered(mask):
            ix=((rx==r)&mask).nonzero().flatten()
            return ix[(ids[ix]*37+code[ix]).argsort()]
        left=ordered(code<18)
        right=ordered((code>=18)&(code<36))
        clean=ordered(code==36)
        if (len(left)!=2160 or len(clean)!=120 or
                not torch.equal(info[left]+info.new_tensor([0,0,18,0]),info[right])):
            raise ValueError("Missing channel mate or source assignment")
        take=torch.randperm(len(left),generator=gen)
        slots=torch.arange(150*72).view(150,72)%5==r
        batches[:,:72][slots]=left[take]
        batches[:,72:144][slots]=right[take]
        single=torch.arange(150*4).view(150,4)%5==r
        batches[:,144:][single]=clean[torch.randperm(len(clean),generator=gen)]
    return batches


def bank(side):
    shards=[]
    for i in range(SHARDS):
        p=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(p),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Incompatible intervention source")
        shards.append(q["data"])
    data=[torch.cat(t) for t in zip(*shards,strict=True)]
    _,obs,info,_,_,groups,pred=data
    ids,rx,code,scene=info.unbind(1)
    key=ids*37+code
    if (len(ids)!=22200 or ids.unique().numel()!=600 or ids.min()<b.ROLES[side][0] or
            code.min()<0 or code.max()>36 or key.unique().numel()!=22200 or
            torch.bincount(rx).tolist()!=[4440]*5 or
            torch.bincount(scene+1).tolist()!=[600*q for q in (1,4,4,8,4,4,12)] or
            not torch.equal(pred==groups[:,None],obs[:,:,0].bool())):
        raise ValueError("Wrong coverage or class agreement")
    for v in (groups,rx):
        rows=v[key.argsort()].view(600,37)
        if not torch.equal(rows,rows[:,:1].expand_as(rows)):
            raise ValueError("Inconsistent receiver or clean prediction")
    counts=dict(U=dict(packets=600,corrupt=21600*EPOCHS,clean=600*EPOCHS,unique=21600,
                       min_views=36,scenes=[600*q*EPOCHS for q in (4,4,8,4,4,12)],
                       new_unique=10800,noise_twins=10800*EPOCHS),
                clean_groups=torch.bincount(groups[code==36],minlength=b.CLASSES[side]).tolist())
    return data,counts


def fit(side,key,*,seed=SEED,destination=RUN,output_keys=None,definition=metadata,probe=False):
    keys=group(key) if output_keys is None else output_keys
    data,counts=bank(side)
    weights=m.class_weights(F.one_hot(data[5],b.CLASSES[side]).float(),data[2][:,1]).cuda()
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=m.TwinSurface().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    start=time.monotonic()
    hist=[]
    step=0
    for _ in range(EPOCHS):
        total=0.
        for ix in order(data[2],gen):
            x,obs,info,stable,ctrl,classes,pred=[t[ix].cuda() for t in data]
            opt.zero_grad(set_to_none=True)
            clean=F.one_hot(classes,b.CLASSES[side]).float()
            predicted_classes=F.one_hot(pred,b.CLASSES[side]).float()
            loss,stats=m.objective(net(x),obs,stable,ctrl,info[:,1],clean,predicted_classes,weights,config(key))
            if not stats.isfinite().all():
                raise FloatingPointError("Nonfinite twin loss")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            total+=stats
            step+=1
            if step in (1,10) or step%200==0:
                print("FIT",side,key,step,stats.tolist(),round(time.monotonic()-start,2),flush=True)
            if probe:
                break
        hist.append((total/(1 if probe else 150)).tolist())
        if probe:
            break
    if step!=(1 if probe else STEPS):
        raise ValueError("Incomplete joint fitting")
    secs=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=assemble(side,key)
    model.head=net.cpu()
    for k in keys:
        dest=b.RUNS/destination/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,k),history=hist,fields=FIELDS,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=peak if k==keys[0] else 0,seconds=secs if k==keys[0] else 0.))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Only the group lead may fit or predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=old.native.stats,
                      held_evaluator=partial(old.native.fixed.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
