"""Paired source expansion under an unchanged number of optimizer updates."""
import sys
import time
from functools import partial
import torch
import numpy as np
from fingerprint_preserve import FrozenReadout
from torch.nn import functional as F
import bindings as b
import packet_diversity as m
import twin_policy_run as old
from packet_diversity import ARMS,Recovery,first,group,config,choose
from twin_policy_run import SEED,STEPS,EPOCHS,SHARDS
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from risk_field_run import clip_folds
from fit import export,policy

RUN="20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128"
FIELDS=(*old.FIELDS,"status","conditional","anchor_feature","redraw","donor","angular")
evaluate=partial(old.old.native.fixed.evaluate,selector=choose)


def metadata(side,key):
    spec=old.metadata(side,"TWP24")
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                packets=1200,partner_bank=(b.RUNS/RUN/side).as_posix(),
                updates=STEPS if key==first(key) else 0,**config(key))


def assemble(side,key):
    base=old.assemble(side,"TWP24")
    model=Recovery(key,b.N[side])
    model.parent=base.parent
    model.natural=base.natural
    model.hard=base.hard
    return model.eval().requires_grad_(False)


@torch.no_grad()
def smoke(side):
    key=ARMS[24]
    model=assemble(side,key).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    _,y,_,_=next(partner_batches(side,0))
    parts=model.proposals(y)
    for k in group(key):
        model.key=k
        with torch.inference_mode():
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],
                                       atol=.001,rtol=.001)
    results,_=evaluate(model,group(key),y,ref,exact,side)
    if len(results)!=8 or any(v.shape!=(len(y),3) for v in results):
        raise ValueError("Incomplete anchor prediction")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def partners(groups,mates,nl):
    original=old.old.fresh(groups,mates,nl)
    ids=mates[original]
    if (np.any(ids<nl) or not np.array_equal(groups[ids],groups[original]) or
            not np.array_equal(mates[ids],original) or len(np.unique(np.r_[ids,original]))!=1200):
        raise ValueError("Invalid distinct packet or channel group")
    return ids


def partner_batches(side,index):
    return old.batches(side,index,sampler=partners)


def held_bank(side,index,model,reader,exact):
    # Separate diagnostic data. The fitting loader only opens shard*.pt.
    import common_repair
    clean,rx,_=b.roles(side,"U_s")
    held=b.held_ids(side)
    if len(held)!=300 or len(np.unique(held))!=300:
        raise ValueError("Unexpected held U count")
    index_rx=np.searchsorted(np.unique(rx),rx[held])
    take=np.arange(index,300,SHARDS)
    x=b.tensor(clean[held[take]])
    x=x/common_repair.rms(x)
    root=b.source_parent(side)/"R0"
    items=[]
    for scene,view in enumerate(b.VIEWS[1:]):
        array=np.load(root/(view+".npy"),mmap_mode="r",allow_pickle=False)
        if array.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Invalid held observation")
        for j in range(0,len(take),15):
            ix=take[j:j+15]
            y=b.tensor(array[ix,0])
            z,(atoms,w,ref),ctx=model.prepare(y)
            clean_targets=reader(exact(x[j:j+len(ix)]))
            obs,pred,label=old.effects(reader,exact,clean_targets,m.prior.joint.render(z,atoms,w))
            info=torch.tensor([[int(t),int(index_rx[t]),scene] for t in ix])
            items.append([v.cpu() for v in (ctx,obs,info,ref,label,pred)])
    with (b.RUNS/RUN/side/f"held{index}.pt").open("xb") as f:
        torch.save(dict(side=side,index=index,data=[torch.cat(v) for v in zip(*items,strict=True)]),f)


@torch.no_grad()
def prepare(side,index):
    model=assemble(side,ARMS[0]).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    records=[]
    n=0
    for x,y,s,info in partner_batches(side,index):
        if int(info[0,2])==0:
            clean=reader(exact(x))
        z,(atoms,w,control),ctx=model.prepare(y)
        actual=m.prior.joint.render(z,atoms,w)
        obs,pred,groups=old.effects(reader,exact,clean,actual)
        local=m.prior.joint.local
        quiet=local.nd.transplant(s,z)[0][:,local.BASIS:]-z[:,None]
        stable=old.effects(reader,exact,clean,m.prior.joint.render(z,quiet,w))[0][:,:,:2].contiguous()
        if not all(q.isfinite().all() for q in (obs,stable,ctx)):
            raise FloatingPointError("Nonfinite paired response")
        records.append([v.cpu() for v in (ctx,obs,info,stable,control,groups,pred)])
        n+=len(x)
        if n==len(x) or n%1110==0:
            print("PACKETS",side,index,n,flush=True)
    if n!=5550:
        raise ValueError("Incomplete packet measurements")
    held_bank(side,index,model,reader,exact)
    reader.close()
    guard.end_reader(ref)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),
                        data=[torch.cat(v) for v in zip(*records,strict=True)]),f)


def bank(side):
    left,_=old.bank(side)
    pieces=[]
    for i in range(SHARDS):
        q=torch.load(str(b.RUNS/RUN/side/f"shard{i}.pt"),map_location="cpu",mmap=True,weights_only=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong side or source")
        pieces.append(q["data"])
    right=[torch.cat(v) for v in zip(*pieces,strict=True)]
    a,binfo=left[2],right[2]
    mates=np.load(b.source_parent(side)/"mate.npy",allow_pickle=False)
    if (not torch.equal(a[:,1:],binfo[:,1:]) or
            not torch.equal(torch.tensor(mates.tolist(),dtype=torch.long)[a[:,0]],binfo[:,0]) or
            not torch.equal(right[6]==right[5][:,None],right[1][:,:,0].bool())):
        raise ValueError("Mismatched physical pair, scene or pseudo-label")
    data=[torch.cat(v) for v in zip(left,right,strict=True)]
    _,_,info,_,_,labels,_=data
    ids=info[:,0]
    if (ids.unique().numel()!=1200 or ids.min()<b.ROLES[side][0] or
            (ids*37+info[:,2]).unique().numel()!=44400):
        raise ValueError("Bad source coverage")
    values=labels[ids.argsort()].view(1200,37)
    if not torch.equal(values,values[:,:1].expand_as(values)):
        raise ValueError("Changed clean judgment for one packet")
    return data


def schedule(info,epoch,rotate):
    # k and k+18 are noise twins. One member of the physical pair takes both.
    ids,_,code,_=info.unbind(1)
    k=code%18
    second=torch.where(k<12,k>=6,k%2==1)
    # Alternate which physical end gets the first channel realization.
    second=second^(ids.unique(return_inverse=True)[1]%2==1)
    if rotate and epoch%2:
        second=~second
    second=torch.where(code==36,torch.full_like(second,bool(epoch%2)),second)
    return torch.arange(len(info))+len(info)*second.long()


def epoch_rows(info,gen,epoch,rotate):
    original=info[:len(info)//2]
    return schedule(original,epoch,rotate)[old.order(original,gen)]


def statistics(data,side,rotate):
    _,obs,info,_,ref,labels,_=data
    left=info[:len(info)//2]
    sampled=torch.cat([schedule(left,j,rotate) for j in (0,1)])
    expected=43200 if rotate else 21600
    view=info[sampled]
    ids=view[:,0]
    valid=view[:,2]<36
    total=torch.bincount(view[:,3]+1).tolist()
    if (total!=[1200*q for q in (1,4,4,8,4,4,12)] or
            sampled[valid].unique().numel()!=expected or
            torch.unique(ids[valid],return_counts=True)[1].tolist()!=[36]*1200 or
            ids[~valid].unique().numel()!=1200):
        raise ValueError("Physical packet schedule differs from registration")
    rx=view[:,1]
    classes=F.one_hot(labels[sampled],b.CLASSES[side]).float()
    weights=m.prior.class_weights(classes,rx)
    rate=m.anchor.prior_rate(obs[sampled],ref[sampled],rx)
    coverage=dict(U=dict(packets=1200,channel_groups=600,corrupt=21600*EPOCHS,
                         clean=600*EPOCHS,unique=expected,min_views=expected//1200,
                         scenes=[v*(EPOCHS//2) for v in total[1:]],noise_twins=10800*EPOCHS),
                  clean_groups=classes[~valid].sum(0).long().tolist())
    return weights,rate,coverage


def fit(side,key,*,seed=SEED,destination=RUN,output_keys=None,definition=metadata,probe=False):
    keys=group(key) if output_keys is None else output_keys
    data=bank(side)
    rotate=config(key)["rotate"]
    weights,rate,counts=statistics(data,side,rotate)
    weights=weights.cuda()
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=m.StatusNet().cuda()
    net.constant.copy_(rate)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    start=time.monotonic()
    hist=[]
    step=0
    for epoch in range(EPOCHS):
        total=0.
        for ix in epoch_rows(data[2],gen,epoch,rotate):
            x,obs,info,stable,ctrl,classes,pred=[t[ix].cuda() for t in data]
            opt.zero_grad(set_to_none=True)
            clean=F.one_hot(classes,b.CLASSES[side]).float()
            predicted_classes=F.one_hot(pred,b.CLASSES[side]).float()
            loss,stats=m.objective(net(x,ctrl),obs,stable,ctrl,info[:,1],clean,predicted_classes,weights,config(key))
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
        return smoke(side)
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
                      evaluator=evaluate,summarize=old.old.native.stats,
                      held_evaluator=partial(old.old.native.fixed.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
