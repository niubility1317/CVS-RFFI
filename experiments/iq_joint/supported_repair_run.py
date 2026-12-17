"""Train on fixed same-side counterfactual costs, never on identities or panels."""
import sys
import time
import torch

import bindings as b
import efficient_run as clean
from action_surface_run import RUN as BANK, coverage, SHARDS, DRAW_SEED, STEPS
from supported_repair import ARMS,ValueHead,ValueInverse,objective,targets
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from measure_run import predict_native
from packet_metric_run import RUN as PARENT
from risk_field_run import entry,clip_folds


RUN="20261217-phase1-iq-supported-repair-wisig-lora-m16-r69"
SEED=2026121901


def metadata(side,key):
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Invalid conditional benefit row")
    i=ARMS.index(key)
    return dict(side=side,stage=key,teacher=True,rule=i%4,local=i>=4,steps=STEPS,base_steps=0,
                seed=SEED,draw_seed=DRAW_SEED,bank=(b.RUNS/BANK/side).as_posix(),
                source=(b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side).as_posix(),
                parent=entry(side).as_posix(),reader_seed=clean.reader_seed(side),
                U_label_reads=0,target_reads=0,labelled_identity_updates=False,
                g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def bank(side,meta):
    bundle=[]
    if b.source_parent(side).as_posix()!=meta["source"]:
        raise ValueError("Mismatch in side-specific source")
    for i in range(SHARDS):
        v=torch.load(b.RUNS/BANK/side/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if (v["side"],v["source"],v["seed"],v["parent"],v["index"])!=(
            side,meta["source"],DRAW_SEED,meta["parent"],i):
            raise ValueError("Wrong source action bank")
        bundle.append(v["data"])
    features,*labels,info=[torch.cat(t) for t in zip(*bundle,strict=True)]
    counts=coverage(side,info)
    return features.cuda(),[x.cuda() for x in labels],info[:,1].cuda(),counts


def smoke(side):
    key="PV7"
    features,labels,rx,_=bank(side,metadata(side,key))
    model=ValueInverse(key,b.N[side],native_model(side,"PM0",b.RUNS/PARENT)).cuda()
    ix=torch.cat([(rx==j).nonzero().flatten()[:20] for j in range(5)])
    head=model.value
    loss=objective(head,head(features[ix]),features[ix],[v[ix] for v in labels],rx[ix])
    loss.backward()
    if not loss.isfinite() or clip_folds(head).min()<=0:
        raise ValueError("Invalid benefit gradients")
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    # Three clean source packets only. No test query is consumed.
    from refine_run import training_bank
    x=b.tensor(training_bank(side,b.source_parent(side))[:3,0])
    with torch.no_grad():
        v=model.eval()(x)
        torch.testing.assert_close(v[:1],model(x[:1]),rtol=2.e-4,atol=5.e-5)
        scores,_=b.forward(ref,exact(v),side)
        if not scores.isfinite().all() or scores.shape!=(3,b.CLASSES[side]):
            raise ValueError("Wrong source reader")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def train(side,key,out,*,seed=SEED,replicate=None):
    meta=dict(metadata(side,key),seed=seed,stage=key if replicate is None else replicate)
    features,labels,rx,counts=bank(side,meta)
    torch.manual_seed(seed)
    net=ValueHead(key).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    groups=[(rx==j).nonzero().flatten() for j in range(5)]
    step=0
    start=time.monotonic()
    for epoch in range(6):
        order=torch.stack([g[torch.randperm(len(g),device="cuda")] for g in groups],1)
        for batch in order.split(20):
            step+=1
            ix=batch.flatten()
            opt.zero_grad(set_to_none=True)
            result=net(features[ix])
            loss=objective(net,result,features[ix],[u[ix] for u in labels],rx[ix])
            if not loss.isfinite():
                raise FloatingPointError("Invalid risk fit")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            if step in (1,10,STEPS) or step%200==0:
                print("FIT",side,key,step,STEPS,float(loss.detach()),round(time.monotonic()-start,1),
                      "epoch",epoch+1,flush=True)
    if step!=STEPS:
        raise ValueError("Wrong calibration step count")
    fitting_seconds=time.monotonic()-start
    model=ValueInverse(key,b.N[side],native_model(side,"PM0",b.RUNS/PARENT))
    with torch.no_grad():
        admitted=[]
        # Each receiver is evaluated by the benefit head which excluded it.
        for j,index in enumerate(groups):
            samples=[]
            for ix in index.split(100):
                values=net(features[ix])
                gain,valid=targets(features[ix],[t[ix] for t in labels],net.local,net.rule)
                prob=values[2][j].sigmoid() if net.rule else torch.ones_like(valid)
                a=(values[0][j]-values[1][j]).argmax(-1,True)
                picked=gain.gather(-1,a)
                samples.append(torch.stack([valid,prob,(valid-prob).square(),valid*picked],-1).flatten(0,2))
            z=torch.cat(samples)
            admitted.append(dict(fold=j,actual=float(z[:,0].mean()),predicted=float(z[:,1].mean()),
                             brier=float(z[:,2].mean()),conditional_gain=float(z[:,3].sum()/z[:,0].sum().clamp_min(1))))
    model.value.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",model)
    b.save(out/"frozen.json",dict(meta,admitted=admitted,params=sum(p.numel() for p in model.parameters()),
           trainable=sum(p.numel() for p in net.parameters()),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
           seconds=fitting_seconds))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return smoke(side)
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        train(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Wrong benefit checkpoint")
        net=load(out/"final.pt",ValueInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unsupported stage or truth access")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
