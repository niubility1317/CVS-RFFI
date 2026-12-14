"""Fit independent first/steady correction choices on the shared source calibration role."""
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import e112_recovery as job
import e112_matched as matched

SEED=2026122492
GAIN="20261214-phase1-lora-pawr-refit-s2026092702-m2-r01"
SECOND="20261214-phase1-lora-coherent-e112-s2026122491-r01"
ARMS=["raw","matched","joint","adaptive"]


def load_pair(project):
    gain=project/"runs"/GAIN/"adapt"
    post=project/"runs"/SECOND/"lora"
    m=job.read(gain/"frozen.json")
    t=job.read(post/"frozen.json")
    if (m["run"]!=GAIN or m["parent"]!="20261214-phase1-lora-pawr18-practical-m24-r02"
            or m["teacher"]!=job.SAT or m["teacher_seed"]!=job.READER or m["seed"]!=2026121477
            or m["target_reads"] or m["truth_reads"] or m["steps"]!=5000 or m["gate_packets"]!=2400
            or t["reader"]!=job.SAT or t["epoch"]!=112 or t["seed"]!=job.READER or t["model_seed"]!=job.SEED
            or t["target_reads"] or t["U_truth_reads"] or t["steps"]!=4200):
        raise ValueError("Incompatible source models")
    a,b=matched.MatchedGain(),matched.ChirpRecovery()
    for model,file in [(a,gain/"gain.pt"),(b,post/"final.pt")]:
        model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        model.cuda().eval().requires_grad_(False)
    return a,b


def paired(src):
    x,rx,_,_=job.full.source_role(src,job.full.source_contract(src),"U_s")
    if len(x)!=25200:
        raise ValueError("Unexpected U role")
    prev=np.random.default_rng(2026121477).permutation(len(x))[22800:]
    rng=np.random.default_rng(job.SEED)
    curr=np.concatenate([rng.permutation(np.flatnonzero(rx==r))[-480:] for r in np.unique(rx)])
    ids=np.intersect1d(prev,curr)
    if len(ids)!=243 or len(np.unique(rx[ids]))!=5:
        raise ValueError("Expected 243 packets outside the two final waveform fits")
    job._wave,job._rx=x[ids],rx[ids]
    yield job._wave
    # Fresh streams for all six source conditions. The same physical ID stays in one fold.
    job.SEED=SEED
    try:
        for j in range(1,7):
            job._levels=np.full(len(ids),j)
            yield job.simulate((0,len(ids)))
    finally:
        job.SEED=2026122491


def ridge(x,y):
    fits=[]
    fold=torch.randperm(243,generator=torch.Generator().manual_seed(SEED)).remainder(4).repeat(7)
    if x.shape[0]!=len(fold) or y.shape!=(len(fold),12) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid counterfactual features or supervision")
    for k in range(4):
        xx=x[fold!=k].double()
        yy=y[fold!=k].double()
        mu,sd=xx.mean(0),xx.std(0).clamp_min(1e-4)
        z=((xx-mu)/sd).clamp(-4,4)
        offset=yy.mean(0)
        normal=z.T@z+.15*len(xx)*torch.eye(z.shape[1],dtype=z.dtype)
        beta=torch.linalg.solve(normal,z.T@(yy-offset))
        fits.append(tuple(w.float() for w in (mu,sd,beta,offset)))
    return fits


@torch.no_grad()
def learn(base,out,cfg):
    f,exact,project=job.teacher(base,cfg)
    a,b=load_pair(base)
    start=time.monotonic()
    stream=paired(Path(cfg["source_root"]))
    clean=next(stream)
    probe=job.tensor(clean[:8])
    ref=exact(probe)
    if (ref-project(probe)).abs().mean()>.002 or f(ref)[0].shape!=(8,10):
        raise ValueError("Unexpected W24 input")
    print("SOURCE_SMOKE",job.READER,112,flush=True)
    labels=f(exact(job.tensor(clean)))[0].argmax(1)
    xs,ys=[],[]
    import itertools
    for ix,vals in enumerate(itertools.chain([clean],stream)):
        for i in range(0,len(vals),16):
            y=job.tensor(vals[i:i+16])
            g,h=a(y),b(y)[2]
            options=matched.menu(y,g,h)
            logits=f(exact(options.flatten(0,1)))[0].reshape(len(y),12,10)
            classes=labels[i:i+len(y),None,None].expand(-1,12,1)
            margin=logits.gather(2,classes).squeeze(2)-logits.scatter(2,classes,-torch.inf).amax(2)
            utility=.6*(margin>0).float()+.4*margin/(2+margin.abs())
            xs.append(matched.evidence(y,g,h).cpu())
            ys.append((utility-utility[:,:1]).cpu())
        print("ASSESS",ix,len(vals),flush=True)
    policy=ridge(torch.cat(xs),torch.cat(ys))
    torch.save(dict(gain=a.state_dict(),second=b.state_dict(),policy=policy),out/"adaptive.pt")
    torch.save(a.state_dict(),out/"matched.pt")
    reload=matched.Recovery(out/"adaptive.pt","cuda")
    torch.testing.assert_close(matched.Recovery(out/"matched.pt","cuda")(probe),a(probe))
    if not torch.isfinite(reload(probe)).all():
        raise ValueError("Nonfinite reload")
    job.save(out/"frozen.json",dict(parent=GAIN,other=SECOND,seed=SEED,fit=243,views=7,reader=job.SAT,
                                    epoch=112,target_reads=False,U_truth_reads=False,seconds=time.monotonic()-start))
    print("ROUTER_FROZEN",flush=True)


def predict(base,out,cfg):
    status=job.read(out/"frozen.json")
    if status["seed"]!=SEED or status["reader"]!=job.SAT or status["target_reads"] or status["U_truth_reads"]:
        raise ValueError("Invalid source freeze")
    f,exact,_=job.teacher(base,cfg)
    model=matched.Recovery(out/"adaptive.pt","cuda")
    def paths(y):
        g,h=model.gain(y),model.second(y)[2]
        output,_=matched.choose(y,g,h,model.policy)
        return g,h,output
    job.ARMS=ARMS
    job.evaluate(base,out,cfg,paths,f,exact)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    base,out=map(Path,sys.argv[1:3])
    ctx=job.bind(base)
    if sys.argv[3]=="fit":
        learn(base,out,ctx)
        os.execv(sys.executable,[sys.executable,"-Bu",__file__,str(base),str(out),"predict"])
    elif sys.argv[3]=="predict":
        predict(base,out,ctx)
    else:
        raise ValueError("Unknown stage")
