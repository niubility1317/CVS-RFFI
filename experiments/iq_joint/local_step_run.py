"""Train per-region step estimates using only independent same-side intervention records."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import fingerprint_preserve_run as fp
import path_replay_run as hx
from action_surface_run import coverage,energy,load_order,load_trace,read_hard,training_bank,extra_bank,SHARDS
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from local_step import (ARMS,PROPOSALS,STEPS,Pool,Trust,Recovery,first,group,design,combine,
                        effects,local_reference,loss_function)
from measure_run import held
from panel import PANEL
from predict import decide
from risk_field_run import clip_folds

RUN="20261217-phase1-iq-local-action-wisig-lora-m32-r81"
SEED=2026122402
DRAW=2026122401
UPDATES=1200


def metadata(side,key):
    joint,physics,local,consensus=design(key)
    m=fp.metadata(side,"FP1")
    del m["objective"]
    return dict(m,stage=key,seed=SEED,draw_seed=DRAW,steps=UPDATES,batch=100,origin=first(key),
                reused=first(key)!=key,updates=UPDATES if first(key)==key else 0,
                proposals=[(b.RUNS/hx.RUN/side/k/"final.pt").as_posix() for k in PROPOSALS],
                joint=joint,physics=physics,local=local,consensus=consensus,
                bank=(b.RUNS/RUN/side).as_posix(),shared_prediction=first(key))


def load_pool(side):
    net=Pool(b.N[side])
    net.base=native_model(side,"TC1",b.RUNS/fp.TC)
    state=net.base.state_dict()
    for i,key in enumerate(PROPOSALS):
        ref=native_model(side,key,b.RUNS/hx.RUN)
        if any(not torch.equal(v,state[k]) for k,v in ref.parent.state_dict().items()):
            raise ValueError("Source editors do not share the fixed anchor")
        net.edits[i]=ref.editor
    return net.eval().requires_grad_(False)


def records(ref,exact,project,side,current,clean,signal,teacher,pool):
    base,changes,inputs,delta=pool(current)
    alphas=base.real.new_tensor(STEPS)
    grid=base[:,None,None]+changes[:,:,None]*alphas[None,None,:,None]
    waves=torch.cat((base[:,None],grid.flatten(1,2)),1)
    logits=torch.cat([b.forward(ref,exact(v),side)[0] for v in waves.flatten(0,1).split(48)])
    logits=logits.reshape(len(base),13,-1)
    gains=effects(logits,teacher)
    with torch.enable_grad():
        z=base.detach().requires_grad_(True)
        prediction=b.forward(ref,project(z),side)[0]
        kl=F.kl_div(prediction.log_softmax(1),teacher.softmax(1),reduction="sum")
        gradient=torch.autograd.grad(kl,z)[0].detach()
    fields=local_reference(delta,gradient,base,fp.alignment(side,signal,clean),current,signal)
    if not all(t.isfinite().all() for t in (inputs,gains,fields,gradient)):
        raise ValueError("Non-finite counterfactual")
    return inputs,gains,fields,base,changes,delta


def check_real(side,pool,ref,exact,current,tensors):
    x,gains,fields,base,changes,delta=tensors
    head=Trust().cuda()
    with torch.enable_grad():
        rx=torch.arange(len(x),device="cuda")%5
        loss=loss_function("LSA15",head(x),gains,fields,rx)
        loss.backward()
        if not loss.isfinite() or clip_folds(head).min()<=0:
            raise FloatingPointError("Missing fold gradients")
    scores=head(x)
    for i,k in enumerate(PROPOSALS):
        m=native_model(side,k,b.RUNS/hx.RUN).cuda()
        torch.testing.assert_close(base+changes[:,i],m(current),atol=5.e-5,rtol=2.e-4)
        del m
    for key in group("LSA12"):
        net=Recovery(key,b.N[side])
        net.pool,net.trust=pool,head
        z=combine(base,delta,head.allocate(key,*scores))
        torch.testing.assert_close(z,net(current),rtol=0.,atol=0.)
        torch.testing.assert_close(z[:1],net(current[:1]),atol=5.e-5,rtol=3.e-4)
        if not torch.isfinite(b.forward(ref,exact(z),side)[0]).all():
            raise FloatingPointError("Unable to read selected correction")


def fresh(groups,mates,nl):
    occupied=np.r_[fp.subset(nl,len(groups)),fp.draw_ids(groups,mates,nl,fp.OLD_DRAW).ravel(),
                   fp.extra_ids(groups,mates,nl,fp.EXTRA).ravel(),fp.fresh(groups,mates,nl).ravel()]
    free=np.arange(len(mates))<mates
    free[occupied]=False
    free[mates[occupied]]=False
    rng=np.random.default_rng(DRAW)
    rows=[]
    for g in np.unique(groups):
        take=(groups==g)&free
        l=rng.choice(np.flatnonzero(take[:nl]),40,replace=False)
        u=nl+rng.choice(np.flatnonzero(take[nl:]),120,replace=False)
        rows.append(np.concatenate((l.reshape(4,-1),u.reshape(4,-1)),1))
    ids=np.stack(rows,1)
    if ids.shape!=(4,5,40) or np.intersect1d(ids,occupied).size:
        raise ValueError("Invalid source packet partition")
    return ids


@torch.no_grad()
def prepare(side,index,smoke=False):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    ids=fresh(groups,mates,nl)[index].flatten()
    trace=load_trace(side,len(bank))
    hard,htags=read_hard(side,src,len(bank))
    pool=load_pool(side).cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    def read(z):
        return b.forward(ref,exact(z),side)[0]
    gen=torch.Generator(device="cuda").manual_seed(DRAW+index+1)
    chunk=10 if side=="lora" else 40
    out=[]
    for start in range(0,len(ids),chunk):
        pos=ids[start:start+chunk]
        x=b.tensor(bank[pos,0])
        teacher=read(x)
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
                record=records(ref,exact,project,side,current,x,s,teacher,pool)
                if smoke:
                    check_real(side,pool,ref,exact,current,record)
                    guard.end_reader(ref)
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                    return
                info=torch.stack((seq,torch.full_like(seq,start//40),torch.full_like(seq,code),scene),1)
                out.append([v.cpu() for v in (*record[:3],info)])
        print("STEP_BANK",side,index,start+chunk,len(out)*chunk,flush=True)
    guard.end_reader(ref)
    data=[torch.cat(v) for v in zip(*out,strict=True)]
    if len(data[-1])!=5000:
        raise ValueError("Partial source shard")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=data),f)


def bank(side):
    data=[]
    for i in range(SHARDS):
        q=torch.load(b.RUNS/RUN/side/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if q["meta"]!=metadata(side,ARMS[0]) or q["index"]!=i:
            raise ValueError("Wrong side or source bank")
        data.append(q["data"])
    inputs,gains,fields,info=[torch.cat(v) for v in zip(*data,strict=True)]
    counts=coverage(side,info)
    return inputs.cuda(),gains.cuda(),fields.cuda(),info[:,1].cuda(),counts


def fit(side,lead):
    fit_group(side,group(lead),b.RUNS/RUN/side,bank(side),metadata,lead)


def fit_group(side,keys,folder,dataset,definition,objective,*,seed=SEED):
    lead=keys[0]
    inputs,targets,fields,rx,counts=dataset
    torch.manual_seed(seed)
    net=Trust().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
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
            loss=loss_function(objective,net(inputs[ix]),targets[ix],fields[ix],rx[ix])
            if not loss.isfinite():
                raise FloatingPointError("Invalid training loss")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            total+=loss.detach()
            step+=1
            if step in (1,10) or step%200==0:
                print("FIT",side,lead,step,UPDATES,float(loss),round(time.monotonic()-start,2),flush=True)
        history.append(float(total/200))
    if step!=UPDATES:
        raise ValueError("Unexpected fitting budget")
    elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=Recovery(objective,b.N[side])
    model.pool=load_pool(side)
    model.trust=net.cpu()
    for key in keys:
        dest=folder/key
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,key),history=history,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               peak_MiB=peak if key==lead else 0,seconds=elapsed if key==lead else 0.))
        print("FROZEN",side,key,lead,flush=True)


def evaluate(net,keys,y,ref,exact,side):
    base,_,inputs,delta=net.pool(y)
    estimate=net.trust(inputs)
    outputs=[]
    audit=[]
    for key in keys:
        weights=net.trust.allocate(key,*estimate)
        z=combine(base,delta,weights)
        if not z.isfinite().all():
            raise FloatingPointError("Nonfinite waveform")
        pred=decide(ref,exact(torch.cat((y,z))),side).chunk(2)
        edit=(power(z-y).mean(1)/power(y).mean(1).clamp_min(1.e-18)).sqrt()
        audit.append(torch.stack((weights.sum(1).mean(1), (weights.sum(1)>0).float().mean(1),
                                  (power(z-base).mean(1)/power(base).mean(1).clamp_min(1.e-12)).sqrt()),1))
        outputs.append(np.asarray(torch.stack((*pred,edit),1).cpu().tolist(),dtype=np.float32))
    return outputs,audit


@torch.no_grad()
def predict(side,lead):
    predict_group(side,group(lead),b.RUNS/RUN/side,metadata,group(lead))


@torch.no_grad()
def predict_group(side,keys,folder,definition,rules):
    lead=keys[0]
    net=load(folder/lead/"final.pt",Recovery(rules[0],b.N[side]))
    for key in keys:
        actual=b.read(folder/key/"frozen.json")
        if any(actual.get(k)!=v for k,v in definition(side,key).items()):
            raise ValueError("Wrong seed, side, fitting or rule")
        # The selection may be shared only across numerically identical frozen states.
        if key!=lead:
            state=torch.load(folder/key/"final.pt",map_location="cpu",weights_only=True)
            common=net.state_dict()
            if common.keys()!=state.keys() or any(not torch.equal(common[k],state[k]) for k in common):
                raise ValueError("Attempt to share different ranking weights")
    net=net.eval().requires_grad_(False).cuda()
    ref,exact,_=b.get_reader(side)
    # Native held summaries are individual diagnostics of each actual rule.
    for key,rule in zip(keys,rules,strict=True):
        model=Recovery(rule,b.N[side])
        model.pool=net.pool
        model.trust=net.trust
        held(side,key,folder/key,model.eval().requires_grad_(False).cuda(),ref,exact)
    start=time.monotonic()
    values=[{} for _ in keys]
    activity=[{v:[] for v in b.VIEWS} for _ in keys]
    batch=32 if side=="lora" else 256
    calls=0
    for name,view,x,ids in b.observed(side,panel=True):
        records=[[] for _ in keys]
        for i in range(0,len(x),batch):
            y=b.tensor(x[i:i+batch])
            outputs,observed=evaluate(net,rules,y,ref,exact,side)
            for rows,audit in zip(activity,observed,strict=True):
                rows[view].append(audit.cpu())
            calls+=len(set(map(id,outputs)))
            for rows,item in zip(records,outputs,strict=True):
                rows.append(item)
        for data,rows in zip(values,records,strict=True):
            data[name+"__"+view]=np.concatenate(rows)
            if ids is not None and view=="clean":
                data[name+"__ids"]=ids
        print("PREDICT_GROUP",side,lead,name,view,len(x),round(time.monotonic()-start,2),flush=True)
    seconds=time.monotonic()-start
    for key,data,actions in zip(keys,values,activity,strict=True):
        dest=folder/key
        stats={}
        for view,values_by_rx in actions.items():
            w,coverage,ratio=torch.cat(values_by_rx).unbind(1)
            stats[view]=dict(n=len(w),active=int((w>0).sum()),weight=float(w.mean()),
                             cells=float(coverage.mean()),median=float(ratio.median()),
                             p95=float(torch.quantile(ratio,.95)),above=int((ratio>.012).sum()))
        b.save(dest/"actions.json",stats)
        with (dest/"predictions.npz").open("xb") as f:
            np.savez_compressed(f,**data)
        b.save(dest/"complete.json",dict(side=side,arm=key,views=list(b.VIEWS),modes=["raw","restored"],
               truth_read=False,seconds=seconds,panel=PANEL,shared_prediction=lead,reader_batches=calls))
        print("PREDICTIONS_FROZEN",side,key,flush=True)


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
