"""Same-source counterfactual timing study with a frozen native reader."""
import sys
import time
import numpy as np
import torch
import bindings as b
import fingerprint_preserve_run as fp
from action_surface_run import coverage,training_bank,extra_bank,read_hard,SHARDS
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from local_step import effects
from measure_run import held
from motion_field import (CUTS,ARMS,Motion,Recovery,first,group,describe,fields,resample,weights,
                          combine,loss_function)
from panel import PANEL
from predict import decide
from risk_field_run import clip_folds

RUN="20261217-phase1-iq-motion-field-wisig-lora-m16-r85"
SEED=2026122501
UPDATES=1200


def metadata(side,key):
    origin=first(key)
    m=fp.metadata(side,"FP0")
    objective=ARMS.index(origin)//2
    return dict(m,stage=key,origin=origin,teacher=objective>0,steps=UPDATES,seed=SEED,
                batch=100,objective=objective,elastic=key!=origin,updates=UPDATES if key==origin else 0,
                shared_prediction=origin,source_bank=m["bank"],bank=(b.RUNS/RUN/side).as_posix())


def signal_for(side,source,info,y):
    bank,extra,hard=source
    pos=info[:,0].tolist()
    k=int(info[0,2])
    if not (info[:,2]==k).all():
        raise ValueError("Mixed acquisition codes")
    if k==24:
        signal=b.tensor(bank[pos,0])
        torch.testing.assert_close(y,signal)
        return signal
    if 12<=k<18:
        pair=hard[pos,k-12]
    else:
        slot,kind=divmod(k if k<12 else k-18,2)
        pair=bank[pos,1+2*kind:3+2*kind] if slot==0 else extra[pos,slot-1,kind]
    if k<18:
        torch.testing.assert_close(y,b.tensor(pair[:,0]))
    return b.tensor(pair[:,1])


def records(y,z,target,teacher,s,read,profile):
    moved=resample(z,profile)
    candidates=torch.cat((z[:,None],moved),1)
    logits=torch.cat([read(t) for t in candidates.flatten(0,1).split(48)]).reshape(len(z),13,-1)
    identity=effects(logits,teacher).flatten(1,2)[...,1]
    err=power(candidates-target[:,None]).mean(2)
    scale=.01*power(z).mean(1,True)
    wave=(err[:,:1]-err[:,1:])/(err[:,:1]+err[:,1:]+scale+1.e-7)
    def energy(t):
        return power(t[:,32:-32].reshape(len(t),16,-1)).mean(2)
    noise=energy(y-s)
    residual=energy(z-target)
    truth=torch.stack((noise/(noise+energy(s)+1.e-7),residual/(residual+energy(target)+1.e-7)),2)
    x=torch.stack([describe(y,z,cut) for cut in CUTS],1)
    return x,torch.stack((wave,identity),2),truth


@torch.no_grad()
def prepare(side,index,smoke=False):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    source=bank,extra_bank(side,len(bank)),read_hard(side,src,len(bank))[0]
    q=torch.load(str(b.RUNS/fp.RUN/side/f"shard{index}.pt"),weights_only=True,map_location="cpu",mmap=True)
    if any(q.get(k)!=v for k,v in fp.header(side,index).items()):
        raise ValueError("Wrong feature bank, anchor or receiver")
    y0,base,tgt,teacher,*_,info=q["data"]
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    profile=fields(b.N[side]).cuda()
    chunk=10 if side=="lora" else 40
    output=[]
    for start in range(0,len(info),chunk):
        sl=slice(start,start+chunk)
        y,z,target,label=(t[sl].cuda() for t in (y0,base,tgt,teacher))
        s=signal_for(side,source,info[sl],y)
        record=records(y,z,target,label,s,lambda a:b.forward(ref,exact(a),side)[0],profile)
        if not all(t.isfinite().all() for t in record):
            raise FloatingPointError("Invalid motion supervision")
        if smoke:
            net=Recovery(ARMS[-1],b.N[side])
            net.base=native_model(side,"TC1",b.RUNS/fp.TC)
            net=net.cuda().eval()
            torch.testing.assert_close(net.base(y),z,atol=5.e-5,rtol=3.e-4)
            torch.testing.assert_close(net(y)[:1],net(y[:1]),atol=5.e-5,rtol=3.e-4)
            with torch.enable_grad():
                j=torch.arange(len(y),device=y.device)
                loss=loss_function(ARMS[-1],net.head,*record,j%5,j%len(CUTS))
                loss.backward()
                if clip_folds(net.head).min()<=0:
                    raise ValueError("No motion gradient")
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(loss),flush=True)
            return
        output.append([t.cpu() for t in record])
        if start==0 or (start+chunk)%1000==0:
            print("MOTION_BANK",side,index,start+chunk,flush=True)
    guard.end_reader(ref)
    data=[torch.cat(t) for t in zip(*output,strict=True)]
    if len(info)!=5000:
        raise ValueError("Wrong calibration size")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=[*data,info]),f)


def bank(side):
    data=[]
    for i in range(SHARDS):
        q=torch.load(b.RUNS/RUN/side/f"shard{i}.pt",weights_only=True,map_location="cpu")
        if q["meta"]!=metadata(side,ARMS[0]) or q["index"]!=i:
            raise ValueError("Wrong motion partition")
        data.append(q["data"])
    inputs,gains,physical,info=[torch.cat(t) for t in zip(*data,strict=True)]
    return inputs.cuda(),gains.cuda(),physical.cuda(),info[:,1].cuda(),coverage(side,info)


def fit(side,lead):
    fit_group(side,group(lead),b.RUNS/RUN/side,bank(side),metadata,lead)


def fit_group(side,keys,folder,dataset,definition,objective,*,seed=SEED):
    lead=keys[0]
    inputs,targets,fields,rx,counts=dataset
    torch.manual_seed(seed)
    net=Motion().cuda()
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
            j=torch.randint(len(CUTS),(len(ix),),device="cuda")
            loss=loss_function(objective,net,inputs[ix],targets[ix],fields[ix],rx[ix],j)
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
    freeze(side,keys,folder,definition,objective,net,counts,history,elapsed,peak,step)


def freeze(side,keys,folder,definition,objective,net,counts,history,elapsed,peak,step,factory=Recovery):
    lead=keys[0]
    model=factory(objective,b.N[side])
    model.base=native_model(side,"TC1",b.RUNS/fp.TC)
    model.head=net.cpu()
    for key in keys:
        dest=folder/key
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,key),history=history,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               peak_MiB=peak if key==lead else 0,seconds=elapsed if key==lead else 0.))
        print("FROZEN",side,key,lead,flush=True)


def evaluate(net,keys,y,ref,exact,side):
    base=net.base(y)
    inputs=net.inputs(y,base)
    moved=resample(base,net.profile)
    scores=net.head(inputs)[0]
    outputs=[]
    audit=[]
    for key in keys:
        w=net.allocate(key,scores)
        z=combine(base,moved,w)
        if not z.isfinite().all():
            raise FloatingPointError("Nonfinite waveform")
        pred=decide(ref,exact(torch.cat((y,z))),side).chunk(2)
        edit=(power(z-y).mean(1)/power(y).mean(1).clamp_min(1.e-18)).sqrt()
        relative=(power(z-base).mean(1)/power(base).mean(1).clamp_min(1.e-12)).sqrt()
        audit.append(torch.stack((w.sum(1),w[:,6:].sum(1),relative),1))
        outputs.append(np.asarray(torch.stack((*pred,edit),1).cpu().tolist(),dtype=np.float32))
    return outputs,audit


@torch.no_grad()
def predict(side,lead):
    predict_group(side,group(lead),b.RUNS/RUN/side,metadata,group(lead))


@torch.no_grad()
def predict_group(side,keys,folder,definition,rules,factory=Recovery,*,evaluator=evaluate,summarize=None,held_evaluator=None):
    lead=keys[0]
    net=load(folder/lead/"final.pt",factory(rules[0],b.N[side]))
    for key in keys:
        actual=b.read(folder/key/"frozen.json")
        if any(actual.get(k)!=v for k,v in definition(side,key).items()):
            raise ValueError("Motion metadata mismatch")
        # The selection may be shared only across numerically identical frozen states.
        if key!=lead:
            state=torch.load(folder/key/"final.pt",map_location="cpu",weights_only=True)
            common=net.state_dict()
            if common.keys()!=state.keys() or any(not torch.equal(common[k],state[k]) for k in common):
                raise ValueError("Attempt to share different ranking weights")
    net=net.eval().requires_grad_(False).cuda()
    ref,exact,_=b.get_reader(side)
    if held_evaluator is not None:
        held_evaluator(side,keys,folder,net,ref,exact,rules)
    else:
        for key,rule in zip(keys,rules,strict=True):
            model=factory(rule,b.N[side])
            model.base=net.base
            model.head=net.head
            held(side,key,folder/key,model.eval().requires_grad_(False).cuda(),ref,exact)
    if lead==ARMS[-2]:
        from motion_cuts import evaluate as measured_cuts
        measured_cuts(side,net,folder/lead)
    start=time.monotonic()
    values=[{} for _ in keys]
    activity=[{v:[] for v in b.VIEWS} for _ in keys]
    batch=32 if side=="lora" else 256
    calls=0
    for name,view,x,ids in b.observed(side,panel=True):
        records=[[] for _ in keys]
        for i in range(0,len(x),batch):
            y=b.tensor(x[i:i+batch])
            outputs,observed=evaluator(net,rules,y,ref,exact,side)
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
            if summarize is not None:
                stats[view]=summarize(values_by_rx)
                continue
            w,elastic,ratio=torch.cat(values_by_rx).unbind(1)
            stats[view]=dict(n=len(w),active=int((w>0).sum()),weight=float(w.mean()),
                             elastic=float(elastic.mean()),median=float(ratio.median()),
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
