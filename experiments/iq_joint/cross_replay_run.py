"""Five-pass reader adaptation and crossed readouts on frozen same-side low-rank G."""
import sys

import torch
import bindings as b
import centered_run as dc
import noise_action_run as na
import physical_rank_run as lr
import replay_student_run as rs
import student_run as st
from fit import fine_reader, load, policy
from measure_run import predict_native
from panel import CROSS_REPLAY_ARMS as ARMS, LOCAL_REPLAY_ARMS
from predict import decide

RUN="20261216-phase1-iq-cross-replay-recovery-wisig-lora-m48-r51"
PREVIOUS="20261216-phase1-iq-cross-replay-wisig-lora-m48-r49"
PARENTS=("LR2","HR5","DC0","DC1")
STREAMS=tuple(key+"-"+kind for kind in rs.STRATEGIES for key in PARENTS)
PARAMS=2077517
LOCAL_RUN="20261216-phase1-iq-local-cross-replay-wisig-lora-m64-r52"
LOCAL_STREAMS=tuple(key+"-"+na.LocalStudy(key).strategy for key in na.ARMS)


def parameter_count(key):
    if key in na.ARMS:
        return (2118545,2118545,2118545,2118545,2118642,2118739,2118739,2077711)[na.ARMS.index(key)//2]
    return PARAMS


def axes(row):
    if row in LOCAL_REPLAY_ARMS:
        group,fast=divmod(LOCAL_REPLAY_ARMS.index(row),2)
        key=na.ARMS[group]
        kind=na.LocalStudy(key).strategy
        return key,kind,"RS"+str((4 if kind=="fresh" else 0)+fast)
    if row not in ARMS:
        raise ValueError("Unknown crossed row")
    group,index=divmod(ARMS.index(row),6)
    return PARENTS[group],rs.STRATEGIES[index//2],"RS"+str(index)


def stream(row):
    key,kind,_=axes(row)
    return key+"-"+kind


def parent_dir(side,key):
    if side in b.SIDES and key in na.ARMS:
        return b.RUNS/na.RUN/side/key
    if side not in b.SIDES or key not in PARENTS:
        raise ValueError("Unknown crossed parent")
    return b.RUNS/(dc.RUN if key in dc.ARMS else lr.RUN)/side/key


def check_parent(meta,side,src,origin,key):
    expected=st.meta(side,src,origin)
    expected.update(stage=key,params=parameter_count(key),teacher=True,student_to_g=False,
                    g_updated=True,feedback_steps=0,base_steps=6000+st.LONG_STEPS[side])
    if any(meta[k]!=v for k,v in expected.items()):
        raise ValueError("Incompatible low-rank source or parent")


def metadata(side,src,origin,key,kind):
    parent=parent_dir(side,key)
    check_parent(b.read(parent/"frozen.json"),side,src,origin,key)
    return dict(rs.metadata(side,src,origin,kind),adapter=key,frozen_g=str(parent))


def restorer(folder,key):
    if key in na.ARMS:
        model=na.LocalN5(key)
    elif key in PARENTS:
        model=dc.CalibratedN5(key) if key in dc.ARMS else lr.PhysicalN5(lr.config(key)[0])
    else:
        raise ValueError(key)
    return load(folder/"final.pt",model).cuda().eval().requires_grad_(False)


def reference(side,src,origin,old):
    if old not in rs.ARMS[:6]:
        raise ValueError("Unmatched N5 student")
    base=b.RUNS/rs.RUN/side/old
    meta=b.read(base/"frozen.json")
    expected=rs.metadata(side,src,origin,rs.strategy(old))
    expected.update(stage=old,g_updated=False,f_updated=True,student_to_g=False,
                    student_lr=st.hyper(rs.base_method(old)),raw_slots=0)
    if any(meta[k]!=v for k,v in expected.items()):
        raise ValueError("Incorrect reference student")
    ref,_,_=b.get_reader(side)
    return load(base/"reader.pt",fine_reader(ref,side)).eval().requires_grad_(False)


def stream_folder(side,local=False):
    # The stopped r49 controller completed all twelve LoRa streams, no WiSig stream.
    if side not in b.SIDES:
        raise ValueError(side)
    if local:
        return b.RUNS/LOCAL_RUN/side
    return b.RUNS/(PREVIOUS if side=="lora" else RUN)/side


def mapped(path):
    # N607 torch accepts str, but not pathlib.Path, with mmap=True.
    return torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)


def source(side,src,origin,row):
    key,kind,_=axes(row)
    info=metadata(side,src,origin,key,kind)
    data=mapped(stream_folder(side,row in LOCAL_REPLAY_ARMS)/(stream(row)+".pt"))
    rs.validate_stream(data,side,kind,info)
    # Compare actual sampled packet order and same-call signal/noise powers, not classifications.
    original=mapped(b.RUNS/rs.RUN/side/(kind+".pt"))
    check_pair(data,original,rs.metadata(side,src,origin,kind))
    return data


def check_pair(data,original,expected):
    if (original["meta"]!=expected or data["coverage"]!=original["coverage"] or
            not torch.equal(data["ids"],original["ids"]) or
            not torch.allclose(data["dose"],original["dose"],rtol=2e-5,atol=2e-6)):
        raise ValueError("Training observations differ from matched N5 stream")


def run(stage,side,row=None,*,local=False):
    arms,streams,run_id=(LOCAL_REPLAY_ARMS,LOCAL_STREAMS,LOCAL_RUN) if local else (ARMS,STREAMS,RUN)
    if stage in ("train","predict","score") and row not in arms:
        raise ValueError("Wrong crossed experiment")
    if side not in b.SIDES:
        raise ValueError(side)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/run_id/side/row,side,row)
    if stage not in (*streams,"smoke","train","predict"):
        raise ValueError("Unsupported stage or independent LoRa scoring required")
    src,origin=st.joint.origin(side)
    out=b.RUNS/run_id/side
    if stage=="smoke":
        # Exercise the actual mapping route before any training starts.
        if not local and side=="lora":
            for name in ARMS[::2]:
                source(side,src,origin,name)
        else:
            for kind in rs.STRATEGIES:
                old=mapped(b.RUNS/rs.RUN/side/(kind+".pt"))
                rs.validate_stream(old,side,kind,rs.metadata(side,src,origin,kind))
        _,exact,_=b.get_reader(side)
        with torch.no_grad():
            sample=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)[:4]])
            sample=sample/st.power(sample).mean(1,True).sqrt()
            n5=load(origin/"final.pt",st.ActionN5("AF0")).cuda().eval().requires_grad_(False)
            old_input=exact(n5(sample))
            for key in (na.ARMS if local else PARENTS):
                kind=na.LocalStudy(key).strategy if local else "fresh"
                info=metadata(side,src,origin,key,kind)
                g=restorer(parent_dir(side,key),key)
                feat=exact(g(sample))
                if feat.shape!=old_input.shape or not torch.isfinite(feat).all():
                    raise ValueError("Bad restored features")
            for old in rs.ARMS[:6]:
                ref=reference(side,src,origin,old)
                decide(ref,torch.cat((old_input,feat)),side)
        return rs.prepare(side,"fresh",smoke=True,restorer=g,info=info)
    if stage in streams:
        if not local and side=="lora":
            raise ValueError("Reuse the finished LoRa stream")
        key,kind=stage.split("-")
        info=metadata(side,src,origin,key,kind)
        return rs.prepare(side,kind,restorer=restorer(parent_dir(side,key),key),
                          output=out/(stage+".pt"),info=info)
    key,kind,old=axes(row)
    method=rs.base_method(old)
    folder=out/row
    if stage=="train":
        base_steps=6000+st.LONG_STEPS[side]+st.STEPS[side]
        return st.train(side,method,folder,row=row,loader=source,
                        frozen_g=(parent_dir(side,key),parameter_count(key),base_steps))
    meta=b.read(folder/"frozen.json")
    expected=metadata(side,src,origin,key,kind)
    expected.update(stage=row,g_updated=False,f_updated=True,student_lr=st.hyper(method))
    if any(meta[k]!=v for k,v in expected.items()):
        raise ValueError("Incorrect crossed freeze")
    old_student=reference(side,src,origin,old)
    n5=load(origin/"final.pt",st.ActionN5("AF0")).cuda().eval().requires_grad_(False)
    predict_native(side,row,folder,restorer(folder,key),reader_path=folder/"reader.pt",
                   cross=(n5,old_student))


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        st.joint.N5_RUN=st.WISIG_PARENT
    run(*sys.argv[1:])
