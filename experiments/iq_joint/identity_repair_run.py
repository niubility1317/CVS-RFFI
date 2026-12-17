"""Frozen-PAMF fingerprint preservation and rescue on the same-side r92 U draws."""
import sys
import time
import torch
import numpy as np
import bindings as b
import noise_response_run as old
import noise_reentry_run as orig
from fingerprint_preserve import FrozenReadout,intervention
from frozen_guide_run import FrozenStudy
from band_space_data import alignment
from sample_field_run import paired_order
from fit import policy,export
from motion_field_run import predict_group
from predict import decide
from identity_repair import (ARMS,Recovery,Editor,first,design,physical,gradient,
                             strata,rms,energy)

RUN="20261218-phase1-iq-identity-repair-wisig-lora-m16-r93"
SHARDS=old.SHARDS
SEED=2026123101
UPDATES=2400


def metadata(side,key):
    m=old.metadata(side,old.ARMS[0])
    del m["structured"]
    return dict(m,stage=key,origin=key,shared_prediction=key,seed=SEED,rule=design(key),
                teacher=key!=ARMS[0],paired_bank=(b.RUNS/RUN/side).as_posix())


def reference(side,index):
    path=b.RUNS/old.RUN/side/f"shard{index}.pt"
    q=torch.load(str(path),weights_only=True,map_location="cpu",mmap=True)
    if q["index"]!=index or q["meta"]!=old.metadata(side,old.ARMS[0]) or q["waves"].shape!=(10000,8,b.N[side]):
        raise ValueError("Mismatched upstream source draws or dataset")
    return q["waves"],*q["labels"]


@torch.no_grad()
def prepare(side,index,smoke=False):
    waves,scale,_,codes,clean_id,stable_id,prior_id=reference(side,index)
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    stored=[]
    offset=0
    for x,y,s,info,last in old.pool.source_batches(side,index,sampler=old.fresh,draw=old.DRAW):
        sl=slice(offset,offset+len(x))
        if not torch.equal(info.cpu(),codes[sl]):
            raise ValueError("Physical packet, receiver or noise realization mismatch")
        u=waves[sl].cuda()
        torch.testing.assert_close(u[:,0],y/rms(y),rtol=2.e-5,atol=2.e-6)
        torch.testing.assert_close(u[:,6],(y-s)/rms(y),rtol=2.e-5,atol=2.e-6)
        z=u[:,1]*scale[sl].cuda()
        if int(info[0,2])==0:
            clean=reader(exact(x))
        raw=reader(exact(y))[0]
        prior=reader(exact(z))
        if not torch.equal(clean[0].argmax(1).cpu(),clean_id[sl]):
            raise ValueError("Mismatched clean reference")
        effect=intervention(reader,clean,prior)
        labels=strata(clean[0],raw,prior[0],stable_id[sl].cuda(),info[:,2])
        targets=(clean[0],clean[2][:,:,:4],effect,*labels)
        goal=alignment(side,s,x)
        if not all(t.isfinite().all() for t in (goal,*targets)):
            raise FloatingPointError("Invalid identity supervision")
        if smoke:
            model=Recovery(ARMS[-1],b.N[side])
            model.base=orig.assemble(side,"NRE0")
            model=model.eval().cuda()
            torch.testing.assert_close(model(y),z,atol=2.e-5,rtol=2.e-5)
            cost,g=gradient("paired",reader,project,z,targets)
            if not cost.isfinite() or not g.isfinite().all() or not g.abs().sum()>0:
                raise ValueError("No projected gradient from frozen features")
            with torch.no_grad():
                for head in model.head.out:
                    head[-1].weight.normal_(0,.001)
                single=model(y[:1])
                torch.testing.assert_close(single,model(y)[:1],atol=5.e-4,rtol=5.e-4)
            reader.close()
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(cost),flush=True)
            return
        stored.append([t.cpu() for t in (goal,*targets)])
        offset+=len(x)
        if last:
            print("IDENTITY_PAIRS",side,index,offset,flush=True)
    reader.close()
    guard.end_reader(ref)
    if offset!=len(codes):
        raise ValueError("Incomplete source draw bank")
    data=[torch.cat(chunk) for chunk in zip(*stored,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(meta=metadata(side,ARMS[0]),index=index,info=codes,data=data),f)


def bank(side):
    banks=[]
    for i in range(SHARDS):
        waves,scale,_,codes,*_=reference(side,i)
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),weights_only=True,map_location="cpu",mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]) or not torch.equal(codes,q["info"]):
            raise ValueError("Unpaired fingerprint source")
        banks.append((waves[:,:6],scale,codes,*q["data"]))
    counts=old.pool.coverage(side,torch.cat([d[2] for d in banks]))
    counts["surrogate_strata"]=torch.bincount(torch.cat([d[-1] for d in banks]),minlength=5).tolist()
    return banks,counts


def train_step(net,data,ix,rule,reader,project):
    inputs,scale,goal=[data[i].index_select(0,ix).cuda() for i in (0,1,3)]
    z=inputs[:,1]*scale
    proposed=z+scale*net(inputs)
    loss=physical(proposed,z,goal,scale)
    if rule=="physical":
        loss.backward()
        value=ratio=loss.new_zeros(())
    else:
        targets=[t.index_select(0,ix).cuda() for t in data[4:]]
        value,g=gradient(rule,reader,project,proposed,targets)
        p=torch.autograd.grad(loss,proposed)[0]
        # Match RMS in waveform coordinates. Never amplify a vanishing hinge.
        ratio=(.75*p.norm()/g.norm().clamp_min(1.e-10)).clamp_max(1.)
        proposed.backward(p+ratio*g)
    return torch.stack((loss.detach(),value,ratio))


def optimize(banks,side,key,editor,update,rule,reader,project,*,seed=SEED):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=editor().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00001)
    start=time.monotonic()
    step=0
    history=[]
    for _ in range(6):
        total=0.
        for i in torch.randperm(SHARDS,generator=gen).tolist():
            data=banks[i]
            for ix in paired_order(data[2],gen):
                opt.zero_grad(set_to_none=True)
                losses=update(net,data,ix,rule,reader,project)
                if not losses.isfinite().all():
                    raise FloatingPointError("Nonfinite preservation loss")
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                step+=1
                total+=losses
                if step in (1,10) or step%200==0:
                    print("FIT",side,key,step,losses.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/400).tolist())
    if step!=UPDATES:
        raise ValueError("Incomplete fingerprint training")
    elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    return net,history,elapsed,peak


def fit(side,key):
    rule=design(key)
    banks,counts=bank(side)
    reader=project=None
    if rule!="physical":
        ref,_,project=b.get_reader(side)
        guard=FrozenStudy("FG04")
        guard.begin_reader(ref)
        reader=FrozenReadout(side,ref)
    net,history,elapsed,peak=optimize(banks,side,key,Editor,train_step,rule,reader,project)
    if reader is not None:
        reader.close()
        guard.end_reader(ref)
    model=Recovery(key,b.N[side])
    model.base=orig.assemble(side,"NRE0")
    model.head=net.cpu()
    dest=b.RUNS/RUN/side/key
    b.save(dest/"coverage.json",counts)
    export(dest/"final.pt",model)
    b.save(dest/"frozen.json",dict(metadata(side,key),history=history,
           params=sum(p.numel() for p in model.parameters()),
           trainable=sum(p.numel() for p in net.parameters()),peak_MiB=peak,seconds=elapsed))
    print("FROZEN",side,key,flush=True)

@torch.no_grad()
def held_group(side,keys,folder,net,ref,exact,rules):
    key=keys[0]
    src=b.source_parent(side)/"R0"
    clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    clean=clean/rms(clean)
    if len(clean)!=300:
        raise ValueError("Wrong held source panel")
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    views={}
    for scene in b.VIEWS[1:]:
        data=np.load(src/(scene+".npy"),allow_pickle=False,mmap_mode="r")
        if data.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Wrong side or source panel")
        observed={}
        for start in range(0,300,24):
            sl=slice(start,start+24)
            x=clean[sl]
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            z,output=net.components(y)
            label=decide(ref,exact(x),side)
            raw=decide(ref,exact(y),side)==label
            prior=decide(ref,exact(z),side)==label
            for k,result in dict(raw=y,anchor=net.base.base.unit.spectral.base(y),
                                 prior=z,full=output).items():
                hits=decide(ref,exact(result),side)==label
                observed.setdefault(k,[]).append(orig.summarize_source(x,s,raw,result,hits,prior).cpu())
        scores={}
        for k,parts in observed.items():
            err,rx,hits,fix,harm,up,down=torch.cat(parts).double().sum(0).tolist()
            scores[k]=dict(agree=int(hits),nmse_x=err/300,mse_rx=rx/300,
                           recovered_agreement=int(fix),lost_agreement=int(harm),
                           fix_prior=int(up),harm_prior=int(down))
        views[scene]=scores
        print("SOURCE_IDENTITY",side,key,scene,flush=True)
    guard.end_reader(ref)
    b.save(folder/key/"ablation.json",dict(n=300,views=views,metric="held source U agreement",
           ablation="anchor is TC1 and prior is SFD11"))
    b.save(folder/key/"receiver.json",views)


def evaluate(net,keys,y,ref,exact,side):
    z,result=net.components(y)
    if not result.isfinite().all():
        raise FloatingPointError("Invalid restored IQ")
    raw=decide(ref,exact(y),side)
    predicted=decide(ref,exact(result),side)
    edit=(rms(result-y)/rms(y)).flatten()
    relative=(energy(result-z)/energy(z).clamp_min(1.e-12)).sqrt()
    return [np.asarray(torch.stack((raw,predicted,edit),1).cpu().tolist(),dtype=np.float32)],[relative]


def stats(values):
    ratio=torch.cat(values)
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)))


def predict(side,lead):
    predict_group(side,(lead,),b.RUNS/RUN/side,metadata,(lead,),Recovery,
                  evaluator=evaluate,summarize=stats,held_evaluator=held_group)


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
