"""One frozen graph per group, four separately frozen decisions and independent scores."""
import sys
import time
import numpy as np
import torch
import bindings as b
import local_step_run as ls
import pair_rank_run as pr
from coordinate_fusion import LOCAL,ARMS,Recovery,first,group,origin,blend,contributions
from export_unified_g import native_model
from fit import policy,load,export
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from panel import PANEL
from predict import decide

RUN="20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83"


def metadata(side,key):
    base=ls.metadata(side,LOCAL[0])
    sources=[(b.RUNS/ls.RUN/side/k/"final.pt").as_posix() for k in LOCAL]
    if origin(key):
        sources.append((b.RUNS/pr.RUN/side/origin(key)/"final.pt").as_posix())
    return dict(side=side,stage=key,origin=first(key),spectral_rule=origin(key),
                source=base["source"],parent=base["parent"],sources=sources,reader_seed=base["reader_seed"],
                steps=0,seed=base["seed"],updates=0,teacher=False,f_updated=False,g_updated=False,
                student_to_g=False,labelled_identity_updates=False,U_label_reads=0,target_reads=0,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0,shared_prediction=first(key))


def assemble(side,key):
    net=Recovery(key,b.N[side])
    if net.pr:
        rank=native_model(side,net.pr,b.RUNS/pr.RUN)
        net.spectral=rank.pool
        net.rank=rank.head
        base=net.spectral.base
    else:
        base=net.anchor=native_model(side,"TC1",b.RUNS/ls.fp.TC)
    state=base.state_dict()
    for i,k in enumerate(LOCAL):
        edit=native_model(side,k,b.RUNS/ls.RUN)
        if any(not torch.equal(v,state[n]) for n,v in edit.pool.base.state_dict().items()):
            raise ValueError("Mismatched TC1")
        if i==0:
            net.edits=edit.pool.edits
            actual=net.edits.state_dict()
        elif any(not torch.equal(v,actual[n]) for n,v in edit.pool.edits.state_dict().items()):
            raise ValueError("Unmatched local editor parameters")
        net.heads[i]=edit.trust
    return net.eval().requires_grad_(False)


@torch.no_grad()
def smoke(side):
    src=b.source_parent(side)
    y=b.tensor(ls.training_bank(side,src)[:5,1])
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    net=assemble(side,ARMS[0]).cuda()
    parts=net.components(y)
    other=native_model(side,net.pr,b.RUNS/pr.RUN).cuda()
    torch.testing.assert_close(parts[0]+parts[1],other(y))
    control=assemble(side,ARMS[-1]).cuda()
    torch.testing.assert_close(control(y),parts[0]+parts[2],atol=2.e-5,rtol=1.e-4)
    for k in group(ARMS[0]):
        net.key=k
        z=blend(k,*parts)
        torch.testing.assert_close(z,net(y),atol=0.,rtol=0.)
        torch.testing.assert_close(z[:1],net(y[:1]),atol=5.e-5,rtol=3.e-4)
        if not b.forward(ref,exact(z),side)[0].isfinite().all():
            raise ValueError("Invalid readout")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def bind(side,lead):
    model=assemble(side,lead)
    for key in group(lead):
        out=b.RUNS/RUN/side/key
        export(out/"final.pt",model)
        b.save(out/"frozen.json",dict(metadata(side,key),seconds=0.,peak_MiB=0,trainable=0,
                                      params=sum(p.numel() for p in model.parameters())))
        print("FROZEN_COMPOSITION",side,key,flush=True)


def evaluate(net,keys,y,ref,exact,side):
    parts=net.components(y)
    base,band,detail,whole,local=parts
    outputs=[]
    audit=[]
    for key in keys:
        z=blend(key,*parts)
        if not z.isfinite().all():
            raise FloatingPointError("Nonfinite waveform")
        pred=decide(ref,exact(torch.cat((y,z))),side).chunk(2)
        edit=(power(z-y).mean(1)/power(y).mean(1).clamp_min(1.e-18)).sqrt()
        scale=power(base).mean(1).clamp_min(1.e-12)
        band_size=(power(band).mean(1)/scale).sqrt()
        detail_size=(power(detail).mean(1)/scale).sqrt()
        diff=(power(z-base).mean(1)/scale).sqrt()
        actual_b,actual_d=contributions(key,band,detail,whole,local)
        u=(power(actual_b).mean(1)/scale).sqrt()
        v=(power(actual_d).mean(1)/scale).sqrt()
        audit.append(torch.stack((whole[:,0],local.mean(1),band_size,detail_size,diff,u,v),1))
        outputs.append(np.asarray(torch.stack((*pred,edit),1).cpu().tolist(),dtype=np.float32))
    return outputs,audit


@torch.no_grad()
def predict(side,lead):
    predict_group(side,b.RUNS/RUN/side,group(lead),group(lead),metadata)


@torch.no_grad()
def predict_group(side,folder,keys,rules,definition):
    lead=keys[0]
    net=load(folder/lead/"final.pt",Recovery(rules[0],b.N[side]))
    for key in keys:
        actual=b.read(folder/key/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in definition(side,key).items()):
            raise ValueError("Invalid composition metadata")
        if key!=lead:
            weights=torch.load(folder/key/"final.pt",map_location="cpu",weights_only=True)
            current=net.state_dict()
            if weights.keys()!=current.keys() or any(not torch.equal(weights[k],v) for k,v in current.items()):
                raise ValueError("Different parent state")
    net=net.eval().requires_grad_(False).cuda()
    ref,exact,_=b.get_reader(side)
    for key,rule in zip(keys,rules,strict=True):
        net.key=rule
        ls.held(side,key,folder/key,net,ref,exact)
    net.key=rules[0]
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
            whole,local,band,detail,ratio,u,v=torch.cat(values_by_rx).unbind(1)
            both=(u>1.e-6)&(v>1.e-6)
            balanced=both&(torch.minimum(u,v)*9>=torch.maximum(u,v))
            stats[view]=dict(n=len(whole),weighted_both=int(both.sum()),balanced=int(balanced.sum()),
                             intermediate=int(((whole>=.1)&(whole<=.9)).sum()),active=int((ratio>1.e-6).sum()),whole=float(whole.mean()),
                             local=float(local.mean()),median=float(ratio.median()),
                             p95=float(torch.quantile(ratio,.95)),above=int((ratio>.012).sum()),
                             band_only=int(((band>1.e-6)&(detail<=1.e-6)).sum()),
                             detail_only=int(((band<=1.e-6)&(detail>1.e-6)).sum()),
                             both=int(((band>1.e-6)&(detail>1.e-6)).sum()))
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
        return smoke(side)
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only group leads own fitting and prediction")
    if stage=="bind":
        bind(side,key)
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
