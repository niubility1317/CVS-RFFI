"""Learn source-only correction directions. Share one frozen prior per output pair."""
import sys
import numpy as np
import torch
import bindings as b
import identity_repair_run as old
from direction_student import (ARMS,Analysis,Predictor,Recovery,first,group,config,
                               decode,objective,pack,rms,energy)
from identity_direction import norm,target_step,inner
from fingerprint_preserve import margin
from frozen_guide_run import FrozenStudy
from fit import policy,export
from motion_field_run import predict_group
from predict import decide

RUN="20261218-phase1-iq-direction-student-wisig-lora-m32-r96"
SHARDS=4
FIELDS=("loss","alignment","size","probability","paired")


def metadata(side,key):
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    lead=first(key)
    m=old.metadata(side,"IDP4")
    del m["rule"]
    return dict(m,stage=key,origin=lead,shared_prediction=lead,**config(key),
                updates=old.UPDATES if key==lead else 0,field_bank=(b.RUNS/RUN/side).as_posix())


def build_targets(ref,side,dsp,obs,z,goal,label,aim):
    with torch.enable_grad():
        u=z.detach().requires_grad_(True)
        rep=dsp(u)
        logits=b.forward(ref,rep if side=="lora" else rep[:,0],side)[0]
        gap=margin(logits,label)
        jac,sensor=torch.autograd.grad(gap.sum(),(u,rep))
    h=(aim-gap.detach()).relu()
    desired=target_step(z,jac,h,goal)
    need=gap.detach()<0
    length=(norm(desired)/norm(z).clamp_min(1.e-10)).flatten()
    return dsp(obs),rep.detach(),jac,sensor,need,length.clamp_min(1.e-8).log()


def source(side,index):
    data=old.bank(side)[0][index]
    size,info=data[1],data[2]
    if size.shape!=(10000,1) or info.shape!=(10000,4):
        raise ValueError("Wrong source geometry")
    return data


@torch.no_grad()
def prepare(side,index,smoke=False):
    data=source(side,index)
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    dsp=Analysis(b.N[side]).cuda().bind(project)
    saved=[]
    for pos in range(0,len(data[2]),100):
        items=[]
        for j in range(pos,pos+100,25):
            sl=slice(j,j+25)
            waves=data[0][sl,:2].cuda()
            z=waves[:,1]*data[1][sl].cuda()
            targets=build_targets(ref,side,dsp,waves[:,0],z,*[data[i][sl].cuda() for i in (3,7,8)])
            if not all(t.isfinite().all() for t in targets):
                raise FloatingPointError("Nonfinite direction target")
            if smoke:
                native=project(z)
                torch.testing.assert_close(targets[1] if side=="lora" else targets[1][:,0],native)
                with torch.enable_grad():
                    u=z.detach().requires_grad_(True)
                    value=margin(b.forward(ref,project(u),side)[0],data[7][sl].cuda())
                    other=torch.autograd.grad(value.sum(),u)[0]
                torch.testing.assert_close(targets[2],other,rtol=2.e-4,atol=2.e-6)
                parent=old.orig.assemble(side,"NRE0").cuda()
                _,y,_,_,_=next(old.old.pool.source_batches(side,index,sampler=old.old.fresh,draw=old.old.DRAW))
                for lead in (ARMS[0],ARMS[-2]):
                    model=Recovery(lead,b.N[side])
                    model.base=parent
                    model.dsp=dsp
                    model=model.cuda().eval().requires_grad_(False)
                    for key in group(lead):
                        model.key=key
                        with torch.inference_mode():
                            out=model(y)
                            one=model(y[:1])
                        torch.testing.assert_close(out[:1],one,atol=7.e-4,rtol=5.e-4)
                        if not b.forward(ref,exact(out),side)[0].isfinite().all():
                            raise ValueError("Invalid actual readout")
                guard.end_reader(ref)
                print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                return
            items.append([t.cpu() for t in targets])
        saved.append([torch.cat(col) for col in zip(*items,strict=True)])
        if pos==0 or (pos+100)%2000==0:
            print("FIELD_BANK",side,index,pos+100,flush=True)
    guard.end_reader(ref)
    output=[torch.cat(col) for col in zip(*saved,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),dsp=dsp.cpu().state_dict(),
                        info=data[2],targets=output),f)


def bank(side,cfg):
    banks,counts=old.bank(side)
    result=[]
    dsp=Analysis(b.N[side])
    for i,data in enumerate(banks):
        path=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]) or not torch.equal(q["info"],data[2]):
            raise ValueError("Wrong source, pair order or teacher")
        if not i:
            dsp.load_state_dict(q["dsp"],strict=True)
        elif any(not torch.equal(v,q["dsp"][k]) for k,v in dsp.state_dict().items()):
            raise ValueError("Different source DSP coefficients")
        obs,prior,jac,sensor,need,size=q["targets"]
        if cfg["dsp"]:
            values=obs,prior,sensor
        else:
            values=data[0][:,0],data[0][:,1],jac
        result.append((*values[:2],data[2],values[2],need,size,data[9]))
    lengths=torch.cat([a[5][a[4]] for a in result])
    if not len(lengths):
        raise ValueError("Missing repair supervision")
    return result,counts,dsp,lengths.mean()


def step(net,data,ix,cfg,reader,project):
    obs,prior,target,need,size,conf=[data[i].index_select(0,ix).cuda() for i in (0,1,3,4,5,6)]
    if not cfg["dsp"]:
        obs,prior,target=pack(obs),pack(prior),pack(target)
    proposal=net(obs,prior)
    loss,values=objective(proposal,target,need,size,conf,cfg)
    loss.backward()
    return values


def fit(side,key,*,seed=old.SEED,run_id=RUN,definition=metadata,suffix=""):
    cfg=config(key)
    banks,counts,dsp,center=bank(side,cfg)
    def factory():
        net=Predictor(cfg["rank"])
        net.center.copy_(center)
        return net
    net,hist,secs,peak=old.optimize(banks,side,key+suffix,factory,step,cfg,None,None,seed=seed)
    model=Recovery(key,b.N[side])
    model.base=old.orig.assemble(side,"NRE0")
    model.dsp=dsp
    model.head=net.cpu()
    for rule in group(key):
        k=rule+suffix
        dest=b.RUNS/run_id/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,k),history=hist,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in net.parameters()),size_center=float(center),
               peak_MiB=peak if rule==key else 0,seconds=secs if rule==key else 0.))
        print("FROZEN",side,k,flush=True)


@torch.no_grad()
def held_group(side,keys,folder,net,ref,exact,rules):
    src=b.source_parent(side)/"R0"
    x0=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    x0=x0/rms(x0)
    if len(x0)!=300:
        raise ValueError("Unexpected held sample count")
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    views={k:{} for k in keys}
    diagnostics={}
    for scene in b.VIEWS[1:]:
        arr=np.load(src/(scene+".npy"),allow_pickle=False,mmap_mode="r")
        if arr.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Wrong side or held panel")
        observed={}
        details=[]
        for start in range(0,300,24):
            sl=slice(start,start+24)
            x=x0[sl]
            y,s=b.tensor(arr[sl,0]),b.tensor(arr[sl,1])
            z=net.base.baseline(y)
            direction,p,size=net.action(y,z)
            label=decide(ref,exact(x),side)
            raw=decide(ref,exact(y),side)==label
            prior=decide(ref,exact(z),side)==label
            with torch.enable_grad():
                u=z.detach().requires_grad_(True)
                rep=net.dsp(u)
                logits=b.forward(ref,rep if side=="lora" else rep[:,0],side)[0]
                jac=torch.autograd.grad(margin(logits,label).sum(),u)[0]
            cos=(inner(jac,direction)/(norm(direction)*norm(jac)).clamp_min(1.e-18)).flatten()
            details.append(torch.stack((p,cos,(~prior).float(),(p>=.5).float(),size.exp()),1).cpu())
            choices=dict(raw=y,anchor=net.base.base.unit.spectral.base(y),prior=z)
            for k,rule in zip(keys,rules,strict=True):
                choices[k]=decode(z,direction,p,size,rule)
            for k,result in choices.items():
                hits=decide(ref,exact(result),side)==label
                observed.setdefault(k,[]).append(old.orig.summarize_source(x,s,raw,result,hits,prior).cpu())
        scores={}
        for k,parts in observed.items():
            err,rx,hits,fix,harm,up,down=torch.cat(parts).double().sum(0).tolist()
            scores[k]=dict(agree=int(hits),nmse_x=err/300,mse_rx=rx/300,
                           recovered_agreement=int(fix),lost_agreement=int(harm),
                           fix_prior=int(up),harm_prior=int(down))
        p,cos,need,act,amp=torch.cat(details).double().unbind(1)
        diagnostics[scene]=dict(n=len(p),need=int(need.sum()),selected=int(act.sum()),
                                selected_need=int((act*need).sum()),p_need=float((p*need).sum()),
                                p_safe=float((p*(1-need)).sum()),cos_need=float((cos*need).sum()),
                                cos_safe=float((cos*(1-need)).sum()),amp=float(amp.sum()))
        for k in keys:
            views[k][scene]=dict(raw=scores["raw"],anchor=scores["anchor"],prior=scores["prior"],full=scores[k])
        print("SOURCE_FIELD",side,keys[0],scene,flush=True)
    guard.end_reader(ref)
    for k in keys:
        b.save(folder/k/"ablation.json",dict(n=300,views=views[k],metric="held source U agreement",
                ablation="anchor is TC1 and prior is SFD11"))
    b.save(folder/keys[0]/"receiver.json",diagnostics)


def evaluate(net,keys,y,ref,exact,side):
    z=net.base.baseline(y)
    d,p,a=net.action(y,z)
    raw=decide(ref,exact(y),side)
    outputs=[]
    audit=[]
    for k in keys:
        out=decode(z,d,p,a,k)
        if not out.isfinite().all():
            raise FloatingPointError("Nonfinite learned correction")
        pred=decide(ref,exact(out),side)
        edit=(energy(out-y)/energy(y).clamp_min(1.e-12)).sqrt()
        ratio=(energy(out-z)/energy(z).clamp_min(1.e-12)).sqrt()
        outputs.append(np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32))
        audit.append(torch.stack((ratio,p),1))
    return outputs,audit


def stats(values):
    ratio,prob=torch.cat(values).unbind(1)
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                probability=float(prob.mean()),selected=int((prob>=.5).sum()))


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only the primary row may fit and predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=stats,held_evaluator=held_group)
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
