"""Measure new independent simulator noise for the same PDV4 packet/channel pairs."""
import sys
import time
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import noise_rotation as m
import packet_diversity_run as parent
from packet_diversity_run import old,SEED,STEPS,EPOCHS
from noise_rotation import ARMS,Recovery,first,group,config,choose
from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from risk_field_run import clip_folds
from fit import export,policy

RUN="20261219-phase1-iq-noise-rotation-wisig-lora-m64-r130"
SHARDS=2*parent.SHARDS
DRAW=2026123201
ORDER=2026123211
DRAWS=8
EXTRA=DRAWS-2
FIELDS=parent.FIELDS[:-1]
evaluate=partial(old.old.native.fixed.evaluate,selector=choose)


def metadata(side,key):
    return dict(parent.metadata(side,"PDV0"),stage=key,origin=first(key),
                shared_prediction=first(key),updates=STEPS if key==first(key) else 0,
                noise_bank=(b.RUNS/RUN/side).as_posix(),noise_seed=DRAW,
                schedule_seed=ORDER,noise_draws=DRAWS,**config(key))


def assemble(side,key):
    base=parent.assemble(side,"PDV0")
    model=Recovery(key,b.N[side])
    model.parent=base.parent
    model.natural=base.natural
    model.hard=base.hard
    return model.eval().requires_grad_(False)


def selected(info):
    # First of two measured draws, exactly the physical end used in PDV4.
    left=info[:len(info)//2]
    keep=left[:,2]<18
    a=parent.schedule(left,0,False)[keep]
    b=parent.schedule(left,0,False)[(left[:,2]>=18)&(left[:,2]<36)]
    def code(idx):
        return info[idx,0]*18+info[idx,2]%18
    a=a[code(a).argsort()]
    b=b[code(b).argsort()]
    if not torch.equal(info[b],info[a]+info.new_tensor([0,0,18,0])):
        raise ValueError("Unpaired channel or physical packet")
    return torch.stack((a,b),1)


def signals(side,index):
    endpoint,slice_id=divmod(index,parent.SHARDS)
    left=old.bank(side)[0][2]
    plan=parent.schedule(left,0,False)
    keep=(plan//len(left)==endpoint)&(left[:,2]<18)
    cursor=slice_id*5550
    batches=old.batches if endpoint==0 else parent.partner_batches
    active=[]
    for clean,y,s,meta in batches(side,slice_id):
        sl=slice(cursor,cursor+len(y))
        cursor+=len(y)
        if not torch.equal(meta[:,1:].cpu(),left[sl,1:]):
            raise ValueError("Channel order changed")
        ix=keep[sl].nonzero().flatten()
        if len(ix):
            loc=ix.to(y.device)
            noise=(y[loc]-s[loc]).abs().square().mean(1,True).sqrt()
            active.append((clean[loc],s[loc],noise,meta[loc].cpu(),plan[sl][ix]))
    result=[torch.cat(v) for v in zip(*active,strict=True)]
    if cursor!=(slice_id+1)*5550 or len(result[0])!=1350:
        raise ValueError("Partial fixed-channel intervention")
    return result


def redraw(s,scale,gen):
    return s+scale*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)


@torch.no_grad()
def prepare(side,index,smoke=False):
    model=assemble(side,ARMS[24] if smoke else ARMS[0]).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    x,s,scale,info,indices=signals(side,index)
    generators=[torch.Generator(device="cuda").manual_seed(DRAW+32*index+j)
                for j in range(EXTRA+1)]
    records=[[] for _ in generators]
    batch=15 if side=="lora" else 30
    local=m.prior.joint.local
    start=time.monotonic()
    for j in range(0,len(x),batch):
        sl=slice(j,j+batch)
        clean=reader(exact(x[sl]))
        for d,gen in enumerate(generators):
            y=redraw(s[sl],scale[sl],gen)
            z,(atoms,w,ctrl),ctx=model.prepare(y)
            actual=m.prior.joint.render(z,atoms,w)
            obs,pred,labels=old.effects(reader,exact,clean,actual)
            values=(ctx,obs,ctrl,labels,pred)
            if d<EXTRA:
                quiet=local.nd.transplant(s[sl],z)[0][:,local.BASIS:]-z[:,None]
                stable=old.effects(reader,exact,clean,m.prior.joint.render(z,quiet,w))[0][:,:,:2].contiguous()
                values=(*values,stable)
            if not all(v.isfinite().all() for v in values):
                raise FloatingPointError("Nonfinite teacher record")
            if smoke:
                reader.close()
                parts=model.proposals(y)
                for key in group(ARMS[24]):
                    model.key=key
                    with torch.inference_mode():
                        torch.testing.assert_close(model(y[:1]),choose(key,*parts)[0][:1],
                                                   atol=.001,rtol=.001)
                results,_=evaluate(model,group(ARMS[24]),y,ref,exact,side)
                if len(results)!=8 or any(t.shape!=(len(y),3) for t in results):
                    raise ValueError("Incomplete prediction")
                guard.end_reader(ref)
                print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                return
            records[d].append([v.cpu() for v in values])
        if not j or (j+batch)%270==0:
            print("REDRAW",side,index,j+batch,round(time.monotonic()-start,2),flush=True)
    reader.close()
    guard.end_reader(ref)
    rows=[[torch.cat(v) for v in zip(*items,strict=True)] for items in records]
    # The audit draw is written separately and never opened by bank().
    for name,data in (("audit",rows[-1]),("shard",[torch.stack(v,1) for v in zip(*rows[:-1],strict=True)])):
        with (b.RUNS/RUN/side/f"{name}{index}.pt").open("xb") as f:
            torch.save(dict(meta=metadata(side,ARMS[0]),index=index,kind=name,
                            positions=indices,info=info,data=data),f)


def permute(n,cycle):
    gen=torch.Generator().manual_seed(ORDER+cycle)
    return torch.rand((n,DRAWS),generator=gen).argsort(1).view(n,DRAWS//2,2)


def pair_choice(eligible,epoch):
    cycle,slot=divmod(epoch,DRAWS//2)
    choices=permute(len(eligible),cycle)[:,slot]
    return torch.where(eligible[:,None],choices,choices.new_tensor([0,1]))


def shared_target(hit,ref,enabled):
    delta=hit-hit.gather(2,ref[:,:,None])
    values=torch.stack((delta.relu(),(-delta).relu()),-1)
    return torch.where(enabled[:,None,None],values.mean(1),values[:,:2].mean(1))


def load_records(side,base,kind):
    info=base[2]
    ix=selected(info)[:,0]
    shards=[]
    positions=[]
    for i in range(SHARDS):
        q=torch.load(str(b.RUNS/RUN/side/f"{kind}{i}.pt"),map_location="cpu",
                     mmap=True,weights_only=True)
        if (q['index']!=i or q['kind']!=kind or q['meta']!=metadata(side,ARMS[0]) or
                not torch.equal(q['info'],info[q['positions']])):
            raise ValueError("Inconsistent side, draw or position")
        positions.append(q['positions'])
        shards.append(q['data'])
    ids=torch.cat(positions)
    take=ids.argsort()[ix.argsort().argsort()]
    if not torch.equal(ids[take],ix):
        raise ValueError("Missing or repeated packet/channel")
    data=[torch.cat(items)[take] for items in zip(*shards,strict=True)]
    _,obs,_,labels,pred=data[:5]
    if (not torch.equal(labels,base[5][ix].view(-1,*([1]*(labels.ndim-1))).expand_as(labels)) or
            not torch.equal(pred==labels[...,None],obs[...,0].bool())):
        raise ValueError("Unpaired frozen clean labels")
    return data


def bank(side):
    data=parent.bank(side)
    x,obs,info,stable,ctrl,labels,pred=data
    weights,rate,counts=parent.statistics(data,side,False)
    idx=selected(info)
    nx,no,nc,_,npred,ns=load_records(side,data,"shard")
    if nx.shape[:2]!=(10800,EXTRA):
        raise ValueError("Incomplete rotation")
    ext=info[idx[:,0]].repeat_interleave(EXTRA,dim=0)
    lookup=torch.cat((idx,torch.arange(len(ext)).view(len(idx),EXTRA)+len(info)),1)
    def join(orig,added):
        return torch.cat((orig,added.flatten(0,1)))
    all_data=[join(x,nx),join(obs,no),torch.cat((info,ext)),join(stable,ns),
              join(ctrl,nc),torch.cat((labels,labels[idx[:,0]].repeat_interleave(EXTRA))),join(pred,npred)]
    return all_data,info,lookup,weights,rate,counts


def epoch_rows(info,lookup,enabled,gen,epoch):
    rows=parent.epoch_rows(info,gen,epoch,False)
    channel=info.new_full((len(info),),-1)
    channel[lookup[:,0]]=torch.arange(len(lookup))
    index=channel[rows[:,:72]]
    if (index<0).any() or not torch.equal(lookup[index,1],rows[:,72:144]):
        raise ValueError("Mixed channel pair")
    draw=pair_choice(enabled,epoch)
    rows[:,:72]=lookup[index,draw[index,0]]
    rows[:,72:144]=lookup[index,draw[index,1]]
    return rows,index


def fit(side,key,*,seed=SEED,destination=RUN,output_keys=None,definition=metadata,probe=False):
    keys=group(key) if output_keys is None else output_keys
    cfg=config(key)
    data,original,lookup,weights,rate,counts=bank(side)
    weights=weights.cuda()
    scenes=original[lookup[:,0],3]
    enabled=(scenes==2)|(scenes==5)|cfg["all_scenes"]
    if int(enabled.sum())!=(10800 if cfg["all_scenes"] else 6000):
        raise ValueError("Incorrect rotation exposure")
    U=counts["U"]
    U.update(unique=21600+int(enabled.sum())*EXTRA,min_views=72 if cfg["all_scenes"] else 48,
             additional=int(enabled.sum())*EXTRA,rotating_channels=int(enabled.sum()))
    if cfg["population"]:
        target=shared_target(data[1][lookup][...,0],data[4][lookup],enabled)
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
        rows,channels=epoch_rows(original,lookup,enabled,gen,epoch)
        for ix,ids in zip(rows,channels,strict=True):
            x,obs,info,stable,ctrl,classes,pred=[t[ix].cuda() for t in data]
            opt.zero_grad(set_to_none=True)
            clean=F.one_hot(classes,b.CLASSES[side]).float()
            predicted_classes=F.one_hot(pred,b.CLASSES[side]).float()
            pop=None
            if cfg["population"]:
                shared=target[ids].cuda()
                clean_hit=obs[144:,:,0]
                clean_delta=clean_hit-clean_hit.gather(1,ctrl[144:,None])
                exact=torch.stack((clean_delta.relu(),(-clean_delta).relu()),-1)
                pop=torch.cat((shared,shared,exact))
            loss,stats=m.anchor.objective(net(x,ctrl),obs,stable,ctrl,info[:,1],clean,
                                          predicted_classes,weights,cfg,population=pop)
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
