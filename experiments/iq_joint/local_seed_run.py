"""Paired repetitions of all fresh receiver actions and their own five-pass N5 reader."""
import sys
import torch
import bindings as b
import action_run as first
import noise_action_run as na
import replay_student_run as rs
import student_run as st
from cross_replay_run import mapped
from fit import load, fine_reader, policy
from measure_run import predict_native
from panel import LOCAL_SEED_ARMS as ARMS

RUN="20261216-phase1-iq-local-paired-seeds-wisig-lora-m36-r53"
SEEDS={"B":2026121682,"C":2026121683}


def pairing(row):
    if row not in ARMS:
        raise ValueError("Not in the paired replication")
    return row[:-1],SEEDS[row[-1]],"RS5"+row[-1]


def cache_info(side,src,origin,seed):
    return dict(rs.metadata(side,src,origin,"fresh"),seed=seed)


def source(side,src,origin,row):
    key,seed,_=pairing(row)
    if key!="RS5":
        raise ValueError("Only the five-pass reader uses a cached stream")
    data=mapped(b.RUNS/RUN/side/(row+".pt"))
    return rs.validate_stream(data,side,"fresh",cache_info(side,src,origin,seed))


def check_freeze(m,side,src,origin,row):
    key,seed,_=pairing(row)
    expected=dict(st.meta(side,src,origin),seed=seed,stage=row,g_updated=key!="RS5",
                  student_to_g=False,feedback_steps=0,f_updated=True)
    if key=="RS5":
        expected.update(steps=rs.STEPS[side],strategy="fresh",student_lr=st.hyper("ST3"))
    if any(m[k]!=v for k,v in expected.items()):
        raise ValueError("Wrong side, training role or replication seed")


def run(stage,side,row=None):
    if side not in b.SIDES:
        raise ValueError(side)
    if stage=="smoke":
        src,origin=st.joint.origin(side)
        rs.prepare(side,"fresh",smoke=True,info=cache_info(side,src,origin,SEEDS["B"]))
        first.run("smoke",side,"AF8",seed=SEEDS["B"],row="NA13B",run_id=RUN,
                  study=na.LocalStudy("NA13"))
        return
    key,seed,partner=pairing(row)
    folder=b.RUNS/RUN/side/row
    if stage=="score" and side=="wisig":
        from score import score
        return score(folder,side,row)
    if stage not in ("train","predict"):
        raise ValueError("Unknown stage or independent LoRa scoring required")
    if stage=="train" and key!="RS5":
        return first.run("train",side,"AF8",seed=seed,row=row,run_id=RUN,study=na.LocalStudy(key))
    src,origin=st.joint.origin(side)
    if stage=="train":
        rs.prepare(side,"fresh",info=cache_info(side,src,origin,seed),
                   output=folder.parent/(row+".pt"))
        return st.train(side,"ST3",folder,row=row,loader=source,seed=seed)
    check_freeze(b.read(folder/"frozen.json"),side,src,origin,row)
    n5=load(origin/"final.pt",st.ActionN5("AF0")).cuda().eval().requires_grad_(False)
    if key=="RS5":
        return predict_native(side,row,folder,n5,reader_path=folder/"reader.pt")
    refdir=folder.parent/partner
    check_freeze(b.read(refdir/"frozen.json"),side,src,origin,partner)
    original,_,_=b.get_reader(side)
    matched=load(refdir/"reader.pt",fine_reader(original,side)).eval().requires_grad_(False)
    g=load(folder/"final.pt",na.LocalN5(key)).cuda().eval().requires_grad_(False)
    predict_native(side,row,folder,g,reader_path=folder/"reader.pt",cross=(n5,matched))


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        st.joint.N5_RUN=st.WISIG_PARENT
    run(*sys.argv[1:])
