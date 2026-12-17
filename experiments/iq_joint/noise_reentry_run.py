"""Matched receive-domain noise interventions. All parameters are frozen."""
import sys
import numpy as np
import torch
import bindings as b
import sample_field_run as parent
from branch_impact import features
from export_unified_g import native_model
from fit import export,policy
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from motion_field_run import predict_group
from noise_reentry import (ARMS,KINDS,Recovery,Sensor,first,group,design,combine,
                           consistency,split,select,support,agreement,rms)
from predict import decide

RUN="20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91"
SOURCES=("SFD5","SFD11")


def metadata(side,key):
    kind,rule=design(key)
    m=parent.metadata(side,SOURCES[-1])
    paths=[(b.RUNS/parent.RUN/side/a/"final.pt").as_posix() for a in SOURCES]
    return dict(side=side,stage=key,source=m["source"],reader_seed=m["reader_seed"],
                parent=paths[-1],sources=paths,origin=first(key),shared_prediction=first(key),
                seed=m["seed"],steps=0,updates=0,teacher=False,f_updated=False,g_updated=False,
                labelled_identity_updates=False,student_to_g=False,U_label_reads=0,target_reads=0,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0,band=kind,rule=rule)


def assemble(side,lead,*,suffix="",source_run=parent.RUN):
    if side not in b.SIDES or first(lead)!=lead:
        raise ValueError("Unknown source or nonlead")
    net=Recovery(lead,b.N[side])
    for i,key in enumerate(SOURCES):
        source=native_model(side,key+suffix,b.RUNS/source_run)
        if i==0:
            net.base=source.base
            state=net.base.state_dict()
        elif any(not torch.equal(state[name],v) for name,v in source.base.state_dict().items()):
            raise ValueError("Incompatible restoration bases")
        net.head[i]=Sensor(source.head)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def smoke(side,*,suffix="",source_run=parent.RUN):
    sample=b.tensor(parent.old.training_bank(side,b.source_parent(side))[:4,1])
    net=assemble(side,ARMS[0],suffix=suffix,source_run=source_run).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    z,n,m=net.baseline(sample,estimate=True)
    for key,signal in zip(SOURCES,(n,m),strict=True):
        source=native_model(side,key+suffix,b.RUNS/source_run).cuda()
        base,c=source.base(sample)
        field=source.head(sample,base,c,features(sample,base,c))
        torch.testing.assert_close(signal,field[3]*rms(sample)[None],rtol=0.,atol=0.)
        if key==SOURCES[-1]:
            torch.testing.assert_close(z,source(sample),rtol=0.,atol=0.)
    for j,kind in enumerate(KINDS):
        anchor,second,t,removed,*_=net.components(sample,kind)
        torch.testing.assert_close(z,anchor,atol=0.,rtol=0.)
        for key in group(ARMS[4*j]):
            net.key=key
            result=combine(design(key)[1],anchor,second,t)
            torch.testing.assert_close(net(sample),result,atol=1.e-5,rtol=2.e-5)
            torch.testing.assert_close(net(sample[:1]),result[:1],atol=1.e-4,rtol=5.e-4)
            if not b.forward(ref,exact(result),side)[0].isfinite().all():
                raise FloatingPointError("Nonfinite readout")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,suffix,flush=True)


def bind(side,lead,*,suffix="",source_run=parent.RUN,run_id=RUN,definition=metadata):
    net=assemble(side,lead,suffix=suffix,source_run=source_run)
    for rule in group(lead):
        key=rule+suffix
        dest=b.RUNS/run_id/side/key
        export(dest/"final.pt",net)
        b.save(dest/"frozen.json",dict(definition(side,key),seconds=0.,peak_MiB=0,trainable=0,
               params=sum(p.numel() for p in net.parameters())))
        b.save(dest/"coverage.json",{})
        print("FROZEN_REENTRY",side,key,flush=True)


def oracle_masks(kind,current,ordinary,paired,s):
    # This function is called exclusively on the reserved source panel.
    estimate=ordinary.mean(0)
    actual=current-s
    predicted=support(current-estimate)
    true=support(s)
    if kind=="full":
        return (estimate,actual,actual),predicted,true
    if kind=="agreement":
        cleaned=split(estimate,agreement(ordinary,paired))
        ref=split(actual,agreement(ordinary,paired))
        return (cleaned,ref,ref),predicted,true
    a,b=(predicted,true) if kind=="inside" else (~predicted,~true)
    return (split(estimate,b),split(actual,a),split(actual,b)),predicted,true


def summarize_source(x,signal,raw,y,reference,base):
    return torch.stack((power(y-x).mean(1),power(y-signal).mean(1),reference.float(),
                        (~raw&reference).float(),(raw&~reference).float(),
                        (~base&reference).float(),(base&~reference).float()),1)


@torch.no_grad()
def held_group(side,keys,folder,net,ref,exact,rules):
    kind=design(rules[0])[0]
    path=b.source_parent(side)/"R0"
    clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    clean=clean/rms(clean)
    if len(clean)!=300:
        raise ValueError("Unexpected source panel")
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    summaries={key:{} for key in keys}
    diagnosis={}
    for view in b.VIEWS[1:]:
        arr=np.load(path/(view+".npy"),mmap_mode="r",allow_pickle=False)
        if arr.shape!=(len(clean),2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Wrong source side or order")
        records={}
        quality=[]
        for start in range(0,len(clean),24):
            sl=slice(start,start+24)
            x=clean[sl]
            y,s=b.tensor(arr[sl,0]),b.tensor(arr[sl,1])
            z,q,t,n,ordinary,paired=net.components(y,kind)
            label=decide(ref,exact(x),side)
            truth=lambda u:decide(ref,exact(u),side)==label
            raw,prior=truth(y),truth(z)
            oracle,mhat,m=oracle_masks(kind,y,ordinary,paired,s)
            candidates={"raw":y,"anchor":net.base.unit.spectral.base(y),"prior":z}
            for rule in rules:
                candidates[rule]=combine(design(rule)[1],z,q,t)
            if kind in ("inside","outside"):
                candidates["true_band"]=net.baseline(y-oracle[0])
            candidates["true_noise"]=net.baseline(y-oracle[1])
            if kind in ("inside","outside"):
                candidates["true_both"]=net.baseline(y-oracle[2])
            for k,v in candidates.items():
                correct=raw if k=="raw" else (prior if k=="prior" else truth(v))
                records.setdefault(k,[]).append(summarize_source(x,s,raw,v,correct,prior).cpu())
            err=power(y-n-s).sum(1)
            total=power(y-s).sum(1)
            quality.append(torch.stack((err,total,(m&mhat).sum(1),(m|mhat).sum(1),
                                         m.sum(1),mhat.sum(1)),1).cpu())
        result={}
        for k,pieces in records.items():
            mse,rx,hits,fix,harm,up,down=torch.cat(pieces).double().sum(0).tolist()
            result[k]=dict(agree=int(hits),nmse_x=mse/300,mse_rx=rx/300,
                           recovered_agreement=int(fix),lost_agreement=int(harm),
                           fix_prior=int(up),harm_prior=int(down))
        error,noise,both,union,occupied,predicted=torch.cat(quality).double().sum(0).tolist()
        diagnosis[view]=dict(n=300,kind=kind,outcomes=result,error=error,noise=noise,
                              intersection=both,union=union,exact_bins=occupied,blind_bins=predicted)
        for key,rule in zip(keys,rules,strict=True):
            summaries[key][view]={k:result[k] for k in ("raw","anchor","prior")}
            summaries[key][view]["full"]=result[rule]
        print("SOURCE_INTERVENTION",side,keys[0],view,flush=True)
    guard.end_reader(ref)
    for key in keys:
        b.save(folder/key/"ablation.json",dict(n=300,views=summaries[key],metric="held source U agreement",
               ablation="anchor is TC1, prior is untouched SFD11"))
    b.save(folder/keys[0]/"receiver.json",diagnosis)


def evaluate(net,keys,y,ref,exact,side):
    kind=design(keys[0])[0]
    z,q,t,n,_,_=net.components(y,kind)
    weight=consistency(q-z,-t)
    outputs=[]
    audit=[]
    raw=decide(ref,exact(y),side)
    for key in keys:
        result=combine(design(key)[1],z,q,t)
        if not result.isfinite().all():
            raise FloatingPointError("Nonfinite noise correction")
        pred=decide(ref,exact(result),side)
        def relative(u,v):
            return (power(u).mean(1)/power(v).mean(1).clamp_min(1.e-18)).sqrt()
        edit=relative(result-y,y)
        audit.append(torch.stack((relative(result-z,z),relative(n,y),weight.mean(1)),1))
        outputs.append(np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32))
    return outputs,audit


def stats(values):
    ratio,fraction,weight=torch.cat(values).unbind(1)
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                removed=float(fraction.mean()),agreement=float(weight.mean()))


def predict(side,lead,*,suffix="",run_id=RUN,definition=metadata):
    keys=tuple(k+suffix for k in group(lead))
    predict_group(side,keys,b.RUNS/run_id/side,definition,group(lead),Recovery,
                  evaluator=evaluate,summarize=stats,held_evaluator=held_group)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong side")
    if stage=="smoke":
        return smoke(side)
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only a group lead may assemble models")
    if stage=="bind":
        bind(side,key)
    elif stage=="predict":
        predict(side,key)
    else:
        raise ValueError("Wrong stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
