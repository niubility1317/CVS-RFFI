"""Independent source folds, twin noise supervision and held-receiver evaluation."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

import bindings as b
import efficient_run as clean
from coherent_consensus import phase_tie
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from iq_inverse import delay,power
from many import extra_bank
from many_render import original_layout
from packet_metric_run import RUN as PARENT,subset as original_ids
from path_n5_run import load_trace
from predict import decide
from refine_run import training_bank
from measure_run import predict_native
from risk_field import RiskField,RiskNet,ARMS,FOLDS,observations,energy,cross,risk_loss

RUN="20261217-phase1-iq-risk-field-wisig-lora-m16-r65"
SEED=2026121801
SHARDS=4
STEPS=960


def draw_ids(groups,mates,nl,seed=SEED):
    # The PM0 fitting set and mates of that set are excluded from the new calibration.
    known=original_ids(nl,len(groups))
    allowed=(np.arange(len(mates))<mates)
    allowed[known]=False
    allowed[mates[known]]=False
    rng=np.random.default_rng(seed)
    rows=[]
    if len(np.unique(groups))!=FOLDS:
        raise ValueError("Expected five within-side source receivers")
    for g in np.unique(groups):
        keep=(groups==g)&allowed
        if (groups[mates[keep]]!=g).any():
            raise ValueError("Cross-receiver pair")
        l=rng.choice(np.flatnonzero(keep[:nl]),40,replace=False)
        u=nl+rng.choice(np.flatnonzero(keep[nl:]),120,replace=False)
        rows.append(np.concatenate((l.reshape(SHARDS,-1),u.reshape(SHARDS,-1)),axis=1))
    return np.stack(rows,1)


def risk_target(teacher,h0,pred,h):
    p,q=pred.chunk(2)
    ha,hz=h.chunk(2)
    confidence,label=teacher.softmax(1).max(1)
    def distance(z,u):
        kl=F.kl_div(z.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
        return kl.clamp_min(0)+.6*(1.-F.cosine_similarity(u,h0)).clamp_min(0)
    first,second=distance(p,ha),distance(q,hz)
    change=((p.argmax(1)==label).float()-(q.argmax(1)==label).float())
    return confidence*(.6*change+.4*(second-first)/(.04+second+first))


def load_order(side,src,mates,nl):
    if side=="wisig":
        groups=np.load(src/"receiver.npy",allow_pickle=False)
    else:
        rl=b.roles(side,"L_s")[1]
        ru=b.roles(side,"U_s")[1]
        groups=np.concatenate((rl,np.delete(ru,b.held_ids(side))))
    partners,levels=original_layout(groups,nl)
    if not np.array_equal(partners,mates):
        raise ValueError("Mismatched training bank")
    return groups,levels


def entry(side):
    return b.RUNS/PARENT/side/"PM0"/"final.pt"


@torch.no_grad()
def prepare(side,index,smoke=False):
    src=b.source_parent(side)
    net=native_model(side,"PM0",b.RUNS/PARENT).cuda()
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    ids=draw_ids(groups,mates,nl)[index].flatten()
    rx=np.repeat(np.arange(FOLDS),40)
    trace=load_trace(side,len(mates))
    ref,exact,_=b.get_reader(side)
    check=FrozenStudy("FG04")
    check.begin_reader(ref)
    _,teacher,h0=clean.read_cache(side,b.RUNS/clean.RUN/side)
    gen=torch.Generator(device="cuda").manual_seed(SEED+index+1)
    store=[]
    batch=10 if side=="lora" else 40
    for slot in range(3):
        for kind in range(2):
            for i in range(0,len(ids),batch):
                pos=ids[i:i+batch]
                seq=torch.tensor(pos.tolist(),device="cuda",dtype=torch.long)
                x=b.tensor(bank[pos,0])
                first=(bank[pos,1+2*kind:3+2*kind] if slot==0 else extra[pos,slot-1,kind])
                fresh=extra[pos,slot+2,kind]
                y,s=b.tensor(first[:,0]),b.tensor(first[:,1])
                other,second=b.tensor(fresh[:,0]),b.tensor(fresh[:,1])
                if smoke:
                    for j,obs,sig in ((slot,y,s),(slot+3,other,second)):
                        raw=trace[pos,j,kind,:,11:13]
                        power_tag=torch.frombuffer(bytearray(raw.tobytes()),dtype=torch.float32).reshape(raw.shape).cuda()
                        torch.testing.assert_close(torch.stack((energy(sig),energy(obs-sig)),2),
                                                   power_tag,rtol=2.e-5,atol=2.e-6)
                twin=s+torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=gen)*power(y-s).mean(1,True).sqrt()
                outputs=[]
                for current,physical in ((y,s),(twin,s),(other,second)):
                    a,delta,features,size,gap=observations(net,current)
                    target=x if side=="wisig" else phase_tie(a,x,torch.zeros(len(x),1,device=x.device))[0]
                    noise=current-physical
                    if side=="wisig":
                        noise=delay(noise,-24)
                    score,h=b.forward(ref,exact(torch.cat((a,a+delta))),side)
                    damage=risk_target(teacher[seq],h0[seq],score,h)
                    outputs.append((a,delta,features,size,gap,energy(noise),cross(delta,target-a),damage))
                diff=energy(outputs[0][1]-outputs[1][1])
                instability=diff/(diff+outputs[0][3]+outputs[1][3]+.0001)
                for draw,(a,delta,features,size,gap,noise,dot,damage) in enumerate(outputs):
                    # The independent-channel example has no noise twin in this bundle.
                    # It supervises every other quantity, but not the repeat variance.
                    repeat=instability if draw<2 else torch.full_like(instability,-1.)
                    stats=torch.stack((size,dot,noise,repeat,damage[:,None].expand_as(size)),-1)
                    scene=(levels[pos]+slot)%3+3*kind
                    meta=np.stack((pos,rx[i:i+batch],scene,np.full(len(pos),draw)),axis=1)
                    store.append((features.cpu(),stats.cpu(),torch.tensor(meta.tolist())))
                if smoke:
                    sample=y
                    break
            print("RISK_SOURCE",side,index,slot,kind,len(store)*batch,flush=True)
            if smoke:
                break
        if smoke:
            break
    check.end_reader(ref)
    features,stats,meta=(torch.cat(q) for q in zip(*store,strict=True))
    if not features.isfinite().all() or not stats.isfinite().all():
        raise FloatingPointError("Invalid source response")
    if smoke:
        model=RiskField("RF7",b.N[side],net).cuda().eval()
        z=model(sample)
        torch.testing.assert_close(z[:1],model(sample[:1]),rtol=2.e-4,atol=5.e-5)
        if not z.isfinite().all() or decide(ref,exact(z),side).shape!=(len(z),):
            raise ValueError("Source prediction failed")
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    data=dict(side=side,shard=index,seed=SEED,parent=str(entry(side)),features=features,stats=stats,meta=meta)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(data,f)


def cache(side,root):
    blocks=[]
    for i in range(SHARDS):
        d=torch.load(root/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if (d["side"],d["shard"],d["seed"],d["parent"])!=(side,i,SEED,str(entry(side))):
            raise ValueError("Wrong source response shard")
        blocks.append(d)
    features,stats,meta=[torch.cat([d[name] for d in blocks]) for name in ("features","stats","meta")]
    if not torch.equal(torch.unique(meta[:,0]*18+meta[:,2]*3+meta[:,3],return_counts=True)[1],
                       torch.ones(14400,dtype=torch.long)):
        raise ValueError("Duplicate source conditions or missing sample")
    counts={}
    for role,subset,n in (("L",meta[:,0]<b.ROLES[side][0],200),("U",meta[:,0]>=b.ROLES[side][0],600)):
        group=meta[subset]
        num=torch.unique(group[:,0],return_counts=True)
        if len(num[0])!=n or not (num[1]==18).all():
            raise ValueError("Unbalanced physical exposure")
        per_scene=torch.bincount(group[:,2],minlength=6)
        if not (per_scene==3*n).all():
            raise ValueError("Wrong scene quotas")
        counts[role]=dict(packets=n,corrupt=18*n,clean=0,unique=18*n,min_views=18,
                           scenes=per_scene.tolist(),new_unique=6*n)
    rx=meta[:,1]
    if not torch.equal(torch.bincount(rx),torch.full((FOLDS,),2880)):
        raise ValueError("Unbalanced receivers")
    return features.cuda(),stats.cuda(),rx.cuda(),counts


def metadata(side,key):
    return dict(side=side,stage=key,steps=STEPS,base_steps=0,seed=SEED,
                source=(b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side).as_posix(),
                parent=entry(side).as_posix(),teacher=key in ARMS[4:],reader_seed=clean.reader_seed(side),
                U_label_reads=0,target_reads=0,labelled_identity_updates=False,g_updated=True,
                f_updated=False,student_to_g=False,feedback_steps=0,pseudo_exposure=0,pseudo_accepted=0)


@torch.no_grad()
def held_folds(model,feat,stats,rx):
    results=[]
    for i in range(FOLDS):
        estimates=[]
        ids=(rx==i).nonzero().flatten()
        for idx in ids.split(96):
            f=feat[idx]
            s=stats[idx]
            alpha,spread=model.rule(model(f)[i:i+1],s[...,0],f[...,12])
            loss=2*alpha*s[...,1]-alpha.square()*s[...,0]
            estimates.append(torch.stack((alpha.mean(1),spread.mean(1),loss.mean(1),
                             (loss<0).float().mean(1),s[...,4].mean(1)),1))
        x=torch.cat(estimates)
        results.append(dict(fold=i,n=len(x),mean_alpha=float(x[:,0].mean()),sigma=float(x[:,1].mean()),
                       mean_mse_drop=float(x[:,2].mean()),fraction_harm=float(x[:,3].mean()),
                       full_step_teacher_risk=float(x[:,4].mean())))
    return results


@torch.no_grad()
def clip_folds(net,limit=1.):
    # The leading dimension contains independent receiver folds.
    grads=[p.grad for p in net.parameters()]
    norms=sum(g.reshape(FOLDS,-1).square().sum(1) for g in grads).sqrt()
    if not norms.isfinite().all():
        raise FloatingPointError("Nonfinite risk gradient")
    scale=(limit/(norms+1.e-6)).clamp_max(1.)
    for g in grads:
        g.mul_(scale.view(FOLDS,*([1]*(g.ndim-1))))
    return norms


def train(side,key,folder):
    start=time.monotonic()
    features,stats,rx,coverage=cache(side,folder.parent)
    torch.manual_seed(SEED)
    net=RiskNet(key).cuda()
    groups=torch.stack([(rx==i).nonzero().flatten() for i in range(FOLDS)])
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    for i in range(1,STEPS+1):
        indices=torch.gather(groups,1,torch.randint(groups.size(1),(FOLDS,24),device="cuda")).flatten()
        opt.zero_grad(set_to_none=True)
        loss=risk_loss(net,net(features[indices]),stats[indices],rx[indices])
        if not loss.isfinite():
            raise FloatingPointError("Risk loss")
        loss.backward()
        clip_folds(net)
        opt.step()
        sched.step()
        if i in (1,10,STEPS) or i%240==0:
            print("FIT",side,key,i,STEPS,float(loss),round(time.monotonic()-start,1),0,0,flush=True)
    diagnostic=held_folds(net.eval(),features,stats,rx)
    prior=native_model(side,"PM0",b.RUNS/PARENT)
    model=RiskField(key,b.N[side],prior)
    model.risk.load_state_dict(net.cpu().state_dict())
    b.save(folder/"coverage.json",coverage)
    export(folder/"final.pt",model)
    b.save(folder/"frozen.json",dict(metadata(side,key),folds=diagnostic,
            params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
            peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=time.monotonic()-start))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage.startswith("shard") and stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    if key not in ARMS:
        raise ValueError("Unknown RF row")
    out=b.RUNS/RUN/side/key
    if stage=="train":
        train(side,key,out)
    elif stage=="predict":
        f=b.read(out/"frozen.json")
        if any(k not in f or f[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong risk-field source")
        model=load(out/"final.pt",RiskField(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,model)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unsupported scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
