"""Fixed upstream states and new disjoint U packets for exact-response learning."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import branch_impact_run as pool
import noise_reentry_run as orig
from noise_response import ARMS,Recovery,Transfer,first,group,design,objective,basis,restore,energy,rms
from sample_field_run import paired_order
from fit import policy,export
from motion_field_run import predict_group
from predict import decide
from frozen_guide_run import FrozenStudy
from noise_reentry import consistency

RUN="20261217-phase1-iq-noise-response-wisig-lora-m32-r92"
SEED=2026123002
DRAW=2026123001
SHARDS=4
UPDATES=2400


def metadata(side,key):
    lead=first(key)
    structured,guide,rule=design(key)
    m=orig.metadata(side,"NRE0")
    del m["band"]
    return dict(m,stage=key,origin=lead,shared_prediction=lead,seed=SEED,draw_seed=DRAW,
                rule=rule,structured=structured,teacher=guide,steps=UPDATES,epochs=6,batch=100,
                g_updated=True,updates=UPDATES if key==lead else 0,bank=(b.RUNS/RUN/side).as_posix())


def fresh(groups,mates,nl):
    fp=pool.ls.fp
    used=np.r_[fp.subset(nl,len(groups)),fp.draw_ids(groups,mates,nl,fp.OLD_DRAW).ravel(),
               fp.extra_ids(groups,mates,nl,fp.EXTRA).ravel(),fp.fresh(groups,mates,nl).ravel(),
               pool.ls.fresh(groups,mates,nl).ravel(),pool.fresh(groups,mates,nl).ravel()]
    free=np.arange(len(mates))<mates
    free[:nl]=False
    free[used]=False
    free[mates[used]]=False
    rng=np.random.default_rng(DRAW)
    ids=np.stack([rng.choice(np.flatnonzero(free&(groups==g)),320,replace=False).reshape(4,80)
                  for g in np.unique(groups)],1)
    if ids.shape!=(4,5,80) or np.intersect1d(ids,used).size or np.any(ids<nl):
        raise ValueError("Wrong response partition")
    return ids


def soft_target(clean,noiseless,prior):
    a,b=clean.softmax(1),noiseless.softmax(1)
    p,i=a.max(1,True)
    q,j=b.max(1,True)
    w=(i==j).float()*(p*q).sqrt()
    return w*.5*(a+b)+(1.-w)*prior.softmax(1)


def guided_delta(ref,project,side,raw,teacher):
    # Differentiate the original readout in bounded groups. Only the gradient
    # with respect to the predicted IQ is used, no classifier parameters change.
    values=[]
    derivatives=[]
    for z,t in zip(raw.detach().split(25),teacher.split(25),strict=True):
        with torch.enable_grad():
            u=z.detach().requires_grad_(True)
            logits=b.forward(ref,project(u),side)[0]
            kl=F.kl_div(logits.log_softmax(1),t,reduction="none").sum(1)
            loss=(kl.clamp_min(0.)+.05).log().sum()/len(raw)
            derivatives.append(torch.autograd.grad(loss,u)[0])
            values.append(loss.detach())
    return sum(values),torch.cat(derivatives)


@torch.no_grad()
def prepare(side,index,smoke=False):
    model=orig.assemble(side,"NRE0").cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    def read(u):
        return b.forward(ref,exact(u),side)[0]
    if not smoke:
        cache=torch.empty(10000,8,b.N[side],dtype=torch.complex64)
    meta=[]
    total=0
    for x,y,s,info,last in pool.source_batches(side,index,sampler=fresh,draw=DRAW):
        if total%(25*len(x))==0:
            clean=read(x)
        z,a,c=model.baseline(y,estimate=True)
        inputs=basis(y,z,a.mean(0),c.mean(0))
        code=int(info[0,2])
        if not 18<=code<24:
            target=model.baseline(s) if code!=24 else z
            no_noise=read(target)
            previous=code
        elif code-18!=previous:
            raise ValueError("Redraw without matched original")
        scale=rms(z)
        noise=(y-s)/rms(y)
        step=(target-z)/scale
        prior=read(z)
        soft=soft_target(clean,no_noise,prior)
        waves=torch.cat((inputs,noise[:,None],step[:,None]),1)
        if not all(t.isfinite().all() for t in (waves,soft,scale)):
            raise FloatingPointError("Nonfinite response")
        if smoke:
            net=Recovery(ARMS[0],b.N[side])
            net.base=model
            net=net.cuda().eval()
            n,d=net.head(inputs)
            torch.testing.assert_close(n,inputs[:,2])
            torch.testing.assert_close(d,torch.zeros_like(d))
            parts=net.components(y)
            for k in group(ARMS[0]):
                net.key=k
                result=restore(k,*parts[:3])
                torch.testing.assert_close(net(y),result,rtol=2.e-5,atol=1.e-5)
                torch.testing.assert_close(net(y[:1]),result[:1],rtol=5.e-4,atol=1.e-4)
                if not read(result).isfinite().all():
                    raise ValueError("Invalid restored readout")
            value,gradient=guided_delta(ref,project,side,z,soft)
            if not (value.isfinite() and gradient.isfinite().all() and gradient.abs().sum()>0):
                raise ValueError("Invalid frozen teacher gradient")
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(value),flush=True)
            return
        cache[total:total+len(x)].copy_(waves)
        meta.append([t.cpu() for t in (scale,soft,info,clean.argmax(1),no_noise.argmax(1),prior.argmax(1))])
        total+=len(x)
        if last:
            print("RESPONSE_BANK",side,index,total,flush=True)
    guard.end_reader(ref)
    if total!=10000:
        raise ValueError("Incomplete source bank")
    tensors=[torch.cat(s) for s in zip(*meta,strict=True)]
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),waves=cache,labels=tensors),f)


def bank(side):
    data=[]
    for i in range(SHARDS):
        p=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(p),weights_only=True,map_location="cpu",mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]) or q["waves"].shape!=(10000,8,b.N[side]):
            raise ValueError("Wrong side, seed or waveform geometry")
        data.append((q["waves"],*q["labels"]))
    counts=pool.coverage(side,torch.cat([v[3] for v in data]))
    return data,counts


def train_step(net,data,ix,side,structured,guide,reader):
    waves=data[0].index_select(0,ix).cuda()
    inputs=waves[:,:6]
    n,d=net(inputs)
    basic=objective((n,d),waves[:,6],waves[:,7],inputs,structured)
    if not basic.isfinite():
        raise FloatingPointError("Nonfinite transfer objective")
    if guide:
        ref,project=reader
        proposed=(inputs[:,1]+d)*data[1][ix].cuda()
        loss,g=guided_delta(ref,project,side,proposed,data[2][ix].cuda())
        if not (loss.isfinite() and g.isfinite().all()):
            raise FloatingPointError("Nonfinite fingerprint objective")
        torch.autograd.backward((basic,proposed),(None,.02*g))
    else:
        basic.backward()
        loss=basic.new_zeros(())
    return torch.stack((basic.detach(),loss))


def fit(side,lead):
    structured,guide,_=design(lead)
    banks,counts=bank(side)
    reader=None
    if guide:
        ref,_,project=b.get_reader(side)
        guard=FrozenStudy("FG04")
        guard.begin_reader(ref)
        reader=(ref,project)
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    net=Transfer().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.00001)
    start=time.monotonic()
    step=0
    history=[]
    for _ in range(6):
        total=0.
        for i in torch.randperm(SHARDS,generator=gen).tolist():
            data=banks[i]
            for ix in paired_order(data[3],gen):
                opt.zero_grad(set_to_none=True)
                losses=train_step(net,data,ix,side,structured,guide,reader)
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                step+=1
                total+=losses
                if step in (1,10) or step%200==0:
                    print("FIT",side,lead,step,losses.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/400).tolist())
    if guide:
        guard.end_reader(ref)
    if step!=UPDATES:
        raise ValueError("Incomplete transfer training")
    elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=Recovery(lead,b.N[side])
    model.base=orig.assemble(side,"NRE0")
    model.head=net.cpu()
    for key in group(lead):
        dest=b.RUNS/RUN/side/key
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,key),history=history,
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in net.parameters()),
               peak_MiB=peak if key==lead else 0,seconds=elapsed if key==lead else 0.))
        print("FROZEN",side,key,flush=True)


@torch.no_grad()
def held_group(side,keys,folder,net,ref,exact,rules):
    src=b.source_parent(side)/"R0"
    clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    clean=clean/rms(clean)
    if len(clean)!=300:
        raise ValueError("Wrong source support")
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    views={k:{} for k in keys}
    extra={}
    for scene in b.VIEWS[1:]:
        data=np.load(src/(scene+".npy"),allow_pickle=False,mmap_mode="r")
        if data.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Wrong side or source panel")
        observed={}
        quality=[]
        for start in range(0,len(clean),24):
            sl=slice(start,start+24)
            x=clean[sl]
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            z,q,d,n=net.components(y)
            target=net.base.baseline(s)
            label=decide(ref,exact(x),side)
            match=lambda u:decide(ref,exact(u),side)==label
            raw,prior=match(y),match(z)
            choices=dict(raw=y,anchor=net.base.base.unit.spectral.base(y),prior=z,true_noise=target)
            for k in rules:
                choices[k]=restore(k,z,q,d)
            for k,result in choices.items():
                hits=raw if k=="raw" else (prior if k=="prior" else match(result))
                observed.setdefault(k,[]).append(orig.summarize_source(x,s,raw,result,hits,prior).cpu())
            true_step=target-z
            quality.append(torch.stack((energy(y-n-s),energy(y-s),energy(d-true_step),energy(true_step),
                     energy(d),(d*true_step.conj()).real.mean(1),consistency(q-z,d).mean(1)),1).cpu())
        scores={}
        for k,parts in observed.items():
            err,rx,hits,fix,harm,up,down=torch.cat(parts).double().sum(0).tolist()
            scores[k]=dict(agree=int(hits),nmse_x=err/300,mse_rx=rx/300,
                           recovered_agreement=int(fix),lost_agreement=int(harm),
                           fix_prior=int(up),harm_prior=int(down))
        ne,nt,de,dt,dp,dot,weight=torch.cat(quality).double().sum(0).tolist()
        extra[scene]=dict(n=300,noise_error=ne,noise_energy=nt,step_error=de,
                          step_energy=dt,estimate_energy=dp,dot=dot,agreement_sum=weight,outcomes=scores)
        for k,rule in zip(keys,rules,strict=True):
            views[k][scene]=dict(raw=scores["raw"],anchor=scores["anchor"],prior=scores["prior"],
                                  full=scores[rule])
        print("SOURCE_RESPONSE",side,keys[0],scene,flush=True)
    guard.end_reader(ref)
    for k in keys:
        b.save(folder/k/"ablation.json",dict(n=300,views=views[k],metric="held source U agreement",
                   ablation="anchor is TC1 and prior is SFD11"))
    b.save(folder/keys[0]/"receiver.json",extra)


def evaluate(net,keys,y,ref,exact,side):
    z,q,d,n=net.components(y)
    outputs=[]
    audit=[]
    raw=decide(ref,exact(y),side)
    weight=consistency(q-z,d).mean(1)
    for k in keys:
        result=restore(k,z,q,d)
        if not result.isfinite().all():
            raise FloatingPointError("Nonfinite response")
        predicted=decide(ref,exact(result),side)
        edit=(energy(result-y)/energy(y).clamp_min(1.e-18)).sqrt()
        relative=(energy(result-z)/energy(z).clamp_min(1.e-12)).sqrt()
        fraction=(energy(n)/energy(y).clamp_min(1.e-12)).sqrt()
        audit.append(torch.stack((relative,fraction,weight),1))
        outputs.append(np.asarray(torch.stack((raw,predicted,edit),1).cpu().tolist(),dtype=np.float32))
    return outputs,audit


def predict(side,lead):
    predict_group(side,group(lead),b.RUNS/RUN/side,metadata,group(lead),Recovery,
                  evaluator=evaluate,summarize=orig.stats,held_evaluator=held_group)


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
