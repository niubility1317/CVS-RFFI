"""Grouped identity teachers from paired source U, plus the true simulator noise response."""
import sys
from functools import partial
import torch
import numpy as np
from torch.nn import functional as F
import bindings as b
import action_value as av
import signed_risk as risk
import relative_action_run as prior
import identity_repair_run as training
from identity_direction import norm,target_step
from band_space_data import alignment
from fingerprint_preserve import FrozenReadout,margin
from frozen_guide_run import FrozenStudy
from common_repair import ARMS,Recovery,Generator,config,group,first,choose,objective,rms
from fit import policy,load,export
from predict import decide
from motion_field_run import predict_group

BANK_RUN="20261218-phase1-iq-common-repair-wisig-lora-m48-r112"
RUN="20261218-phase1-iq-common-repair-wisig-lora-m48-r113"
SHARDS=4
SEED=2026123124
value=prior.signed.old
FIELDS=("loss","direction","log_step","event","keep","simulator","twins")


def metadata(side,key):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    base=value.metadata(side,"AVP14")
    del base["kind"]
    links=[(b.RUNS/r/side/k/"final.pt").as_posix()
           for r,k in [(value.RUN,"AVP14"),(prior.signed.RUN,"SRK1")]]
    return dict(base,stage=key,origin=first(key),shared_prediction=first(key),
                parent=links[1],sources=links,seed=SEED,draw_seed=prior.DRAW,packets=1600,
                bank=(b.RUNS/BANK_RUN/side).as_posix(),steps=training.UPDATES,
                updates=training.UPDATES if key==first(key) else 0,**config(key))


def frozen(side,run,key,factory):
    path=b.RUNS/run.RUN/side/key
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in run.metadata(side,key).items()):
        raise ValueError("Different receiver, data or parent for "+key)
    return load(path/"final.pt",factory(key,b.N[side])).eval().requires_grad_(False)


@torch.no_grad()
def anchors(net,left,y):
    base,moves,x=net.library(y)
    a=av.choose("AVP14",base,moves,av.utility(left(x),"twins"))[0]
    fix,harm=risk.probabilities(net.head(x),net.head.factor)
    take=risk.decision(fix-harm,True)
    return a,base+(take[:,:,None]*moves).sum(1)


@torch.no_grad()
def teacher(side,dsp,reader,exact,clean,x,y,s,a,z):
    label=clean[0].argmax(1)
    left=reader(exact(a))[0].argmax(1)
    with torch.enable_grad():
        u=z.detach().requires_grad_(True)
        rep=dsp(u)
        logits,_,features,_,_=reader(rep if side=="lora" else rep[:,0])
        gap=margin(logits,label)
        fields=[]
        for i in (0,1):
            cos=F.cosine_similarity(features[:,:,i],clean[2][:,:,i],dim=2).mean(1)
            fields.append(torch.autograd.grad(cos.sum(),rep,retain_graph=True)[0])
        jac,slope=torch.autograd.grad(gap.sum(),(u,rep))
    state=2*(left!=label).long()+(logits.argmax(1)!=label).long()
    goal=alignment(side,z,x)
    aim=(.25*margin(clean[0],label)).clamp(.1,1.5)
    desired=target_step(z,jac,(aim-gap).relu(),goal)
    size=(norm(desired)/norm(z).clamp_min(1.e-12)).flatten().clamp_min(1.e-8).log()
    obs=dsp(y/rms(y))
    noise=obs-dsp(s/rms(s))
    return obs,rep.detach(),state,size,slope,*fields,noise


@torch.no_grad()
def prepare(side,index,smoke=False):
    parent=frozen(side,prior.signed,"SRK1",risk.Recovery)
    left=frozen(side,value,"AVP14",av.Recovery)
    prior.prev.confirm(parent.library,left.library)
    left.library=parent.library
    parent.cuda()
    left.cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    rows=[]
    n=0
    for x,y,s,info,_ in prior.pool.source_batches(side,index,sampler=prior.fresh,draw=prior.DRAW):
        if int(info[0,2])==0:
            clean=reader(exact(x))
        a,z=anchors(parent,left.head,y)
        obs,rep,*targets=teacher(side,parent.library.dsp,reader,exact,clean,x,y,s,a,z)
        data=[obs,rep,info,*targets]
        if not all(t.isfinite().all() for t in data):
            raise FloatingPointError("Nonfinite common-repair bank")
        if smoke:
            torch.testing.assert_close(a,left(y),atol=.0007,rtol=.0007)
            torch.testing.assert_close(z,parent(y),atol=.0007,rtol=.0007)
            torch.testing.assert_close(rep if side=="lora" else rep[:,0],project(z))
            model=Recovery(ARMS[0],b.N[side])
            model.parent=parent
            model=model.cuda().eval().requires_grad_(False)
            parts=model.proposals(y)
            for key in group(ARMS[0]):
                model.key=key
                out=choose(key,*parts)[0]
                with torch.inference_mode():
                    one=model(y[:1])
                torch.testing.assert_close(one,out[:1],atol=.001,rtol=.001)
                if not reader(exact(out))[0].isfinite().all():
                    raise ValueError("Invalid restoration with actual checkpoint")
            reader.close()
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
        rows.append([t.cpu() for t in data])
        n+=len(x)
        if n==len(x) or n%1000==0:
            print("TEACHER_BANK",side,index,n,flush=True)
    reader.close()
    guard.end_reader(ref)
    if n!=10000:
        raise ValueError("Missing source records")
    bank=[torch.cat(v) for v in zip(*rows,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=bank),f)


def bank(side):
    banks=[]
    for i in range(SHARDS):
        q=torch.load(str(b.RUNS/BANK_RUN/side/f"shard{i}.pt"),map_location="cpu",mmap=True,weights_only=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Different source or upstream teacher")
        banks.append(q["data"])
    info=torch.cat([d[2] for d in banks])
    counts=prior.pool.coverage(side,info)
    state=torch.cat([d[3] for d in banks])
    counts["teacher_state"]={str(i):torch.bincount(state[info[:,3]==i],minlength=4).tolist()
                             for i in range(-1,6)}
    valid=torch.cat([d[4] for d in banks])[state%2==1]
    if not len(valid):
        raise ValueError("Missing source repair examples")
    return banks,counts,valid.mean()


def train_step(net,data,ix,cfg,reader,project):
    obs,prior_frame,*targets=[d.index_select(0,ix).cuda() for j,d in enumerate(data) if j!=2]
    loss,vals=objective(net(obs,prior_frame),targets,cfg)
    loss.backward()
    return vals


def fit(side,key):
    banks,counts,center=bank(side)
    def make():
        net=Generator()
        net.center.copy_(center)
        return net
    head,hist,secs,peak=training.optimize(banks,side,key,make,train_step,config(key),None,None,seed=SEED)
    model=Recovery(key,b.N[side])
    model.parent=frozen(side,prior.signed,"SRK1",risk.Recovery)
    model.head=head.cpu()
    for rule in group(key):
        dest=b.RUNS/RUN/side/rule
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,rule),history=hist,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in head.parameters()),
               log_step_center=float(center),peak_MiB=peak if rule==key else 0,seconds=secs if rule==key else 0.))
        print("FROZEN",side,rule,flush=True)


@torch.no_grad()
def held_group(side,keys,folder,net,ref,exact,rules,*,selector=choose,anchor_name="SRK1"):
    src=b.source_parent(side)/"R0"
    clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    clean=clean/rms(clean)
    if len(clean)!=300:
        raise ValueError("Wrong held support")
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    views={k:{} for k in keys}
    for scene in b.VIEWS[1:]:
        arr=np.load(src/(scene+".npy"),allow_pickle=False,mmap_mode="r")
        if arr.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Wrong side or source panel")
        observed={}
        for start in range(0,300,24):
            sl=slice(start,start+24)
            x=clean[sl]
            y,s=b.tensor(arr[sl,0]),b.tensor(arr[sl,1])
            parts=net.proposals(y)
            label=decide(ref,exact(x),side)
            raw=decide(ref,exact(y),side)==label
            z=parts[0]
            prior_hit=decide(ref,exact(z),side)==label
            choices=dict(raw=y,anchor=z)
            for k in keys:
                choices[k]=selector(k,*parts)[0]
            for k,result in choices.items():
                hits=decide(ref,exact(result),side)==label
                item=training.orig.summarize_source(x,s,raw,result,hits,prior_hit)
                observed.setdefault(k,[]).append(item.cpu())
        result={}
        for k,t in observed.items():
            err,rx,hits,fix,harm,up,down=torch.cat(t).double().sum(0).tolist()
            result[k]=dict(agree=int(hits),nmse_x=err/300,mse_rx=rx/300,
                           recovered_agreement=int(fix),lost_agreement=int(harm),
                           fix_prior=int(up),harm_prior=int(down))
        for k in keys:
            views[k][scene]=dict(raw=result["raw"],anchor=result["anchor"],full=result[k])
        print("SOURCE_REPAIR",side,keys[0],scene,flush=True)
    guard.end_reader(ref)
    for key in keys:
        b.save(folder/key/"ablation.json",dict(n=300,views=views[key],metric="held source U agreement",
               ablation="anchor is "+anchor_name))
    b.save(folder/keys[0]/"receiver.json",views)


def stats(values):
    ratio,factor,p,step=torch.cat(values).unbind(1)
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                mean_factor=float(factor.mean()),mean_miss=float(p.mean()),mean_step=float(step.mean()))


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        banks,_,center=bank(side)
        batch=training.paired_order(banks[0][2],torch.Generator().manual_seed(SEED))[0]
        probe=Generator().cuda()
        probe.center.copy_(center)
        opt=torch.optim.AdamW(probe.parameters(),lr=.0005,weight_decay=.001,fused=True)
        vals=train_step(probe,banks[0],batch,config(ARMS[-1]),None,None)
        torch.nn.utils.clip_grad_norm_(probe.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if not vals.isfinite().all() or not all(t.isfinite().all() for t in probe.parameters()):
            raise FloatingPointError("Invalid source update")
        print("COMMON_BANK_UPDATE_PASS",side,vals.tolist(),flush=True)
        return prepare(side,0,True)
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
                      evaluator=partial(value.evaluate,selector=choose),summarize=stats,
                      held_evaluator=held_group)
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
