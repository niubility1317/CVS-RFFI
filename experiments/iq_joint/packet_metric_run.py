"""Fit a source-only small normal equation, never updating any reader or original estimator."""
import sys
import time
import numpy as np
import torch
import bindings as b
import efficient_run as clean
from coherent_consensus import phase_tie
from coherent_consensus_run import parents as predecessors
from coherent_modes_run import RUN as MODES_RUN
from export_unified_g import native_model
from fit import export, load, policy
from frozen_guide_run import FrozenStudy
from many import extra_bank
from measure_run import predict_native
from packet_metric import ARMS, MetricInverse, fit
from predict import decide
from refine_run import training_bank

RUN="20261217-phase1-iq-packet-metric-wisig-lora-m8-r64"
SEED=2026121791


def parents(side):
    return predecessors(side,"CC3")+[(b.RUNS/MODES_RUN,"CM3")]


def contract(side,key):
    if key not in ARMS or side not in b.SIDES:
        raise ValueError("Invalid metric study")
    guided=key in ("PM1","PM3")
    return dict(side=side,stage=key,steps=3 if guided else 1,base_steps=0,seed=SEED,
                source=(b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side).as_posix(),
                parent=[(root/side/name/"final.pt").as_posix() for root,name in parents(side)],
                teacher=guided,reader_seed=clean.reader_seed(side),target_reads=0,U_label_reads=0,
                labelled_identity_updates=False,g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0,trainable=0,
                fitted_coefficients=54 if key in ARMS[2:] else 9)


def subset(nL,n):
    rng=np.random.default_rng(SEED)
    return np.r_[np.sort(rng.choice(nL,256,replace=False)),
                 np.sort(rng.choice(n-nL,768,replace=False))+nL]


@torch.no_grad()
def bank_features(net,side,src,smoke):
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    indices=subset(b.ROLES[side][0],len(bank))
    batch=16 if side=="lora" else 64
    batches=[]
    for slot in range(3):
        for kind in range(2):
            for i in range(0,len(indices),batch):
                ids=indices[i:i+batch]
                packet=bank[ids,1+2*kind] if slot==0 else extra[ids,slot-1,kind,0]
                x=b.tensor(bank[ids,0])
                y=b.tensor(packet)
                a,terms,w=net.represent(y)
                # Ground orientation in the delayed observation; align the unshifted
                # packet's unknown common phase, gain and ramp to the observed coordinate.
                target=x if side=="wisig" else phase_tie(a,x,torch.zeros_like(w[:,:1]))[0]
                idx=torch.tensor(ids.tolist(),device=y.device,dtype=torch.long)
                batches.append((a,terms,w,target,idx))
                if smoke:
                    return batches,y
            print("CALIBRATE",side,slot,kind,"observations",len(batches)*batch,flush=True)
    return batches,None


def train(side,key,out,smoke):
    src=b.source_parent(side)
    start=time.monotonic()
    components=[native_model(side,name,path) for path,name in parents(side)]
    net=MetricInverse(key,b.N[side],components).cuda().eval().requires_grad_(False)
    batches,y=bank_features(net,side,src,smoke)
    cache=None
    reader=None
    if net.use_teacher:
        ref,exact,project=b.get_reader(side)
        check=FrozenStudy("FG04")
        check.begin_reader(ref)
        _,*cache=clean.read_cache(side,b.RUNS/clean.RUN/side)
        def reader(z):
            return b.forward(ref,project(z),side)
    records=fit(net,batches,reader,cache,SEED)
    if net.use_teacher:
        check.end_reader(ref)
    if smoke:
        with torch.no_grad():
            z=net(y)
            if not z.isfinite().all() or decide(ref,exact(z),side).shape!=(len(y),):
                raise ValueError("Invalid source readout")
            torch.testing.assert_close(z[:1],net(y[:1]),rtol=2.e-4,atol=5.e-5)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    if records[-1]["packets"]!=6144:
        raise ValueError("Wrong number of paired calibration rows")
    b.save(out/"coverage.json",{role:dict(packets=n,unique=n*6,corrupt=n*6,clean=0,min_views=6,
           scenes=[n]*6) for role,n in (("L",256),("U",768))})
    export(out/"final.pt",net)
    b.save(out/"frozen.json",dict(contract(side,key),params=sum(p.numel() for p in net.parameters()),
        peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=time.monotonic()-start,
        solver=records,coefficients=net.coef.tolist()))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if stage=="smoke":
        key="PM3"
    if key not in ARMS or side not in b.SIDES:
        raise ValueError("Wrong metric study")
    out=b.RUNS/RUN/side/key
    if stage in ("train","smoke"):
        train(side,key,out,stage=="smoke")
    elif stage=="predict":
        meta=b.read(out/"frozen.json")
        if any(k not in meta or meta[k]!=v for k,v in contract(side,key).items()):
            raise ValueError("Wrong metric source contract")
        net=load(out/"final.pt",MetricInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Wrong truth side or action")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
