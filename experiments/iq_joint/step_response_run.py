"""Source IQ step curves, with matched no-added-noise interventions and held-out evaluation."""
import sys
from functools import partial
import torch
import bindings as b
import native_detail_run as fixed
from step_response import (ARMS,Curve,Recovery,choose,config,first,group,
                           interventions,nd,objective,unpack)
from risk_field_run import clip_folds
from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy
from fit import policy,export
from motion_field_run import predict_group

RUN="20261218-phase1-iq-step-response-wisig-lora-m48-r117"
SHARDS=fixed.SHARDS
UPDATES=fixed.UPDATES
SEED=2026123126
FIELDS=("total","event","margin","fingerprint","state","noise_effect","paired")
evaluate=partial(fixed.evaluate,selector=choose)


def metadata(side,key):
    m=fixed.metadata(side,fixed.ARMS[0])
    for name in ("identity","physical","swap","rule"):
        del m[name]
    return dict(m,stage=key,origin=first(key),shared_prediction=first(key),
                base_bank=m["bank"],bank=(b.RUNS/RUN/side).as_posix(),
                seed=SEED,steps=UPDATES,updates=UPDATES if key==first(key) else 0,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    old=fixed.old
    model.parent=old.frozen(side,old.prior.signed,"SRK1",old.risk.Recovery)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def prepare(side,index,smoke=False):
    old=fixed.old
    base=fixed.bank(side)[0][index]
    net=assemble(side,ARMS[0]).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    rows=[]
    offset=0
    for x,y,s,info,_ in old.prior.pool.source_batches(side,index,sampler=old.prior.fresh,draw=old.prior.DRAW):
        sl=slice(offset,offset+len(y))
        if not torch.equal(base[2][sl],info.cpu()):
            raise ValueError("Wrong identity, receiver, perturbation or sequence")
        if int(info[0,2])==0:
            clean=reader(exact(x))
        z=net.parent(y)
        waves,coherence=nd.transplant(y,z)
        extra=interventions(z,waves,s)
        t=fixed.effects(reader,exact,clean,z,extra)
        if not t.isfinite().all():
            raise FloatingPointError("Invalid step intervention")
        if smoke:
            x0=nd.local_features(y,z,waves,coherence)
            torch.testing.assert_close(x0,base[0][sl].cuda(),atol=.001,rtol=.001)
            torch.testing.assert_close(nd.waveform(net.parent.library.dsp,y,z),base[3][sl].cuda(),
                                       atol=.001,rtol=.001)
            duplicate=fixed.effects(reader,exact,clean,z,waves)
            torch.testing.assert_close(duplicate,base[1][sl].cuda(),atol=.001,rtol=.001)
            parts=net.proposals(y)
            for key in group(ARMS[0]):
                net.key=key
                with torch.inference_mode():
                    torch.testing.assert_close(net(y[:1]),choose(key,*parts)[0][:1],atol=.001,rtol=.001)
            records,_=evaluate(net,group(ARMS[0]),y,ref,exact,side)
            if len(records)!=6 or any(q.shape!=(len(y),3) for q in records):
                raise ValueError("Incomplete actual output")
            reader.close()
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        rows.append(t[:,1:].cpu())
        offset+=len(y)
        if offset==len(y) or offset%1000==0:
            print("STEP_BANK",side,index,offset,flush=True)
    reader.close()
    guard.end_reader(ref)
    if offset!=len(base[2]) or offset!=10000:
        raise ValueError("Incomplete source curves")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as stream:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),info=base[2],extra=torch.cat(rows)),stream)


def summarize(banks):
    base=torch.cat([d[1] for d in banks])
    scene=torch.cat([d[2][:,3] for d in banks])
    ref,raw,response,impact=unpack(base,torch.cat([d[4] for d in banks]))
    avp=torch.cat([d[5] for d in banks])
    eligible=~ref[:,0,0].bool()&~raw[:,0,0].bool()&~avp
    choices=response[...,0].bool()
    local=choices[:,1:]
    labels=dict(missed=eligible,unit=eligible&local[:,:,-1].any(1),
                any_local=eligible&local.flatten(1).any(1),whole=eligible&choices[:,0].any(1),
                only_negative=eligible&local[:,:,0].any(1)&~local[:,:,1:].flatten(1).any(1),
                added_positive=eligible&local[:,:,1:-1].flatten(1).any(1)&~local[:,:,-1].any(1),
                damage=ref[:,0,0].bool()&~local[:,:,-1].all(1),
                effect_loss=(impact[:,:,0]<0).any(1),effect_gain=(impact[:,:,0]>0).any(1))
    return {str(i):dict(n=int((scene==i).sum()),
                    **{k:int((v&(scene==i)).sum()) for k,v in labels.items()}) for i in range(-1,6)}


def bank(side):
    base,counts=fixed.bank(side)
    banks=[]
    for i,data in enumerate(base):
        p=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(p),map_location="cpu",mmap=True,weights_only=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]) or not torch.equal(data[2],q["info"]):
            raise ValueError("Mismatched action curve cache")
        banks.append([*data[:4],q["extra"],data[5]])
    counts["step_response"]=summarize(banks)
    return banks,counts


def step(net,data,ix,cfg):
    device=next(net.parameters()).device
    x,t,info,iq,extra=[v.index_select(0,ix).to(device) for v in data[:5]]
    loss,stats=objective(net(x,iq),t,extra,info[:,1],cfg)
    if not stats.isfinite().all():
        raise FloatingPointError("Nonfinite training response")
    loss.backward()
    clip_folds(net)
    return stats


def fit(side,key):
    banks,counts=bank(side)
    net,hist,secs,peak=fixed.optimize(banks,side,key,config(key),factory=Curve,update=step,seed=SEED)
    model=assemble(side,key)
    model.head=net.cpu()
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=hist,fields=FIELDS,
          params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
          peak_MiB=peak if k==key else 0,seconds=secs if k==key else 0.))
        print("FROZEN",side,k,flush=True)


def stats(values):
    data=torch.cat(values)
    ratio,w=data[:,0],data[:,1:]
    time=(w[:,1:9]!=0).any(1)
    freq=(w[:,9:]!=0).any(1)
    return dict(n=len(w),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                mean_ratio=float(ratio.mean()),unchanged=int((w==0).all(1).sum()),
                negative=int((w<0).any(1).sum()),multi=int(((w!=0).sum(1)>1).sum()),
                dual=int((time&freq).sum()),time=int(time.sum()),freq=int(freq.sum()))


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=lead:
        raise ValueError("Only group leads own fitting and prediction")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=stats,held_evaluator=partial(fixed.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
