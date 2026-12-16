"""Five-visit N5 replay. Every source packet consumes all six new hard draws in fresh rows."""
import sys
import time
import torch
import numpy as np
import bindings as b
import student_run as st
from action_n5 import ActionN5
from fit import load, policy
from hard_replay import Replay
from measure_run import predict_native
from panel import LONG_REPLAY_ARMS as ARMS

RUN="20261216-phase1-iq-full-hard-student-wisig-lora-m16-r47"
STEPS={"wisig":7834,"lora":20750}
STRATEGIES=("uniform","replay","fresh")


def strategy(row):
    if row not in ARMS:
        raise ValueError(row)
    return STRATEGIES[min(int(row[-1])//2,2)]


def base_method(row):
    i=int(row[-1])
    return "ST"+str(2+i%2+(2 if i>=6 else 0))


def metadata(side,src,origin,kind):
    if kind not in STRATEGIES:
        raise ValueError(kind)
    cfg=st.meta(side,src,origin)
    cfg.update(steps=STEPS[side],strategy=kind)
    return cfg


def check_exposure(kind,coverage):
    for group in coverage.values():
        if group["corrupt"]!=sum(group["scenes"]):
            raise ValueError("Wrong hard draw counts")
        expected=group["packets"]*6 if kind=="fresh" else 0
        if group["new_unique"]!=expected:
            raise ValueError("Every fresh realization must be consumed")
        if kind!="uniform" and (group["min_low_urban"]<4 or group["min_low_suburban"]<2):
            raise ValueError("Hard draw coverage shortfall")


def prepare(side,kind,*,smoke=False,restorer=None,output=None,info=None):
    src,origin=st.joint.origin(side)
    bank=st.training_bank(side,src)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nL=b.ROLES[side][0]
    seed=st.SEED if info is None else info["seed"]
    sampler=Replay(mates,nL,side,seed,src,kind)
    ref,exact,project=b.get_reader(side)
    net=restorer if restorer is not None else load(origin/"final.pt",ActionN5("AF0")).cuda().eval().requires_grad_(False)
    width=16 if side=="lora" else 96
    count=1 if smoke else STEPS[side]
    data=dict(meta=info if info is not None else metadata(side,src,origin,kind),ids=torch.empty(width*count,dtype=torch.long),
              dose=torch.empty(width*count,2))
    start=time.monotonic()
    with torch.no_grad():
        for j in range(0,count,3):
            batches=[sampler(bank,mates,nL,None,width//2,side) for _ in range(min(3,count-j))]
            y=torch.cat([v[2] for v in batches])
            features=project(net(y))
            if not j:
                data["restored"]=torch.empty((width*count,*features.shape[1:]),dtype=features.dtype)
                ids,x,packet,signal,timing,trace=batches[0]
                for k,v in ((11,signal),(12,packet-signal)):
                    torch.testing.assert_close(trace[...,k],st.power(v).reshape(width,-1,64).mean(-1),
                                               rtol=2e-5,atol=2e-6)
            stop=j+len(batches)
            sl=slice(j*width,stop*width)
            data["ids"][sl]=torch.tensor(np.concatenate([v[0] for v in batches]).tolist())
            data["restored"][sl].copy_(features)
            data["dose"][sl].copy_(torch.cat([v[5][...,11:13].mean(1) for v in batches]))
            if j in (0,9) or j%1200==0 or stop==count:
                print("PREPARE",side,kind,stop,count,round(time.monotonic()-start,1),flush=True)
    if smoke:
        return st.train(side,"ST4",None,data,seed=seed)
    data["coverage"]=sampler.coverage()
    check_exposure(kind,data["coverage"])
    for key in ("restored","dose"):
        if not all(t.isfinite().all() for t in data[key].split(4096)):
            raise ValueError("Nonfinite replay input")
    data["seconds"]=time.monotonic()-start
    if output is None:
        output=b.RUNS/RUN/side/(kind+".pt")
    with output.open("xb") as out:
        torch.save(data,out)
    print("SOURCE_CACHED",side,kind,data["seconds"],flush=True)


def source(side,src,origin,row):
    kind=strategy(row)
    data=torch.load(b.RUNS/RUN/side/(kind+".pt"),map_location="cpu",weights_only=True)
    return validate_stream(data,side,kind,metadata(side,src,origin,kind))


def validate_stream(data,side,kind,expected):
    n=STEPS[side]*(16 if side=="lora" else 96)
    shape=(n,6,2,256) if side=="lora" else (n,2,256)
    if (data["meta"]!=expected or data["ids"].shape!=(n,) or
            data["restored"].shape!=shape or data["dose"].shape!=(n,2) or
            not torch.equal(data["ids"][::2],data["ids"][1::2])):
        raise ValueError("Incompatible replay stream")
    check_exposure(kind,data["coverage"])
    return data


def run(stage,side,row=None):
    if side not in b.SIDES:
        raise ValueError(side)
    if stage=="smoke":
        return prepare(side,"fresh",smoke=True)
    if stage in STRATEGIES:
        return prepare(side,stage)
    kind=strategy(row)
    key=base_method(row)
    folder=b.RUNS/RUN/side/row
    if stage=="train":
        st.train(side,key,folder,row=row,loader=source)
    elif stage=="predict":
        src,origin=st.joint.origin(side)
        m=b.read(folder/"frozen.json")
        expected=dict(**metadata(side,src,origin,kind),stage=row,g_updated=False,f_updated=True,
                      student_lr=st.hyper(key))
        if any(m[k]!=v for k,v in expected.items()):
            raise ValueError("Wrong replay checkpoint")
        g=load(folder/"final.pt",ActionN5("AF0")).cuda().eval().requires_grad_(False)
        predict_native(side,row,folder,g,reader_path=folder/"reader.pt")
    elif stage=="score" and side=="wisig":
        from score import score
        score(folder,side,row)
    else:
        raise ValueError("LoRa scored independently")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        st.joint.N5_RUN=st.WISIG_PARENT
    run(*sys.argv[1:])
