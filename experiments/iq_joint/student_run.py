"""PAMF-only adaptation, replaying one matched sequence of fixed native N5 observations."""
import shutil
import sys
import time
import numpy as np
import torch
import bindings as b
import efficient_run as clean
import joint_n5_run as joint
from action_n5 import ActionN5
from action_run import SEED, STEPS, WISIG_PARENT, student_loss
from branch_run import paired_distance
from fit import export, fine_reader, load, policy
from iq_inverse import power
from many import LONG_STEPS
from measure_run import predict_native
from observable_run import TwoVisits
from panel import STUDENT_ARMS as ARMS
from path_n5_run import load_trace
from refine_run import training_bank

RUN="20261216-phase1-iq-frozen-student-wisig-lora-m16-r44"
DIRECT=("ST0","ST1")
HARD=("ST4","ST5")
MIX=("ST6","ST7")
FAST=("ST1","ST3","ST5","ST7")


def hyper(arm):
    if arm not in ARMS:
        raise ValueError("Unknown student row")
    return .000008 if arm in FAST else .000002


def mixture(raw,restored,seed):
    if raw.shape!=restored.shape or raw.size(0)%2:
        raise ValueError("Unpaired replay")
    rng=torch.Generator().manual_seed(seed)
    picks=torch.randint(2,(raw.size(0)//2,),generator=rng,dtype=torch.long)
    picks=2*torch.arange(len(picks))+picks
    mixed=restored.clone()
    for idx in picks.split(2048):
        mixed.index_copy_(0,idx,raw.index_select(0,idx))
    return mixed


def meta(side,src,origin):
    return dict(side=side,seed=SEED,source=str(src),parent=str(origin),steps=STEPS[side],
                reader_seed=clean.reader_seed(side),U_label_reads=0,target_reads=0)


def validate(cache,side,src,origin):
    if cache["meta"]!=meta(side,src,origin):
        raise ValueError("Wrong data, parent or sequence")
    width=16 if side=="lora" else 96
    n=STEPS[side]*width
    expected=(n,6,2,256) if side=="lora" else (n,2,256)
    idx=cache["ids"]
    if (tuple(cache["raw"].shape)!=expected or tuple(cache["restored"].shape)!=expected or
            cache["dose"].shape!=(n,2) or idx.shape!=(n,) or not torch.equal(idx[::2],idx[1::2])):
        raise ValueError("Wrong replay geometry")


def get_labels(side,bank):
    iq,_,labels=b.roles(side,"L_s",labels=True)
    if side=="wisig":
        norm=iq/np.sqrt(np.mean(abs(iq)**2,axis=1,keepdims=True))
        if not np.allclose(norm,bank[:len(labels),0],rtol=1e-5,atol=2e-6):
            raise ValueError("Wrong L_s physical row order")
    return labels


def prepare(side,*,smoke=False):
    src,origin=joint.origin(side)
    bank=training_bank(side,src)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nL=b.ROLES[side][0]
    sample=TwoVisits(mates,nL,side,True,seed=SEED)
    sample.trace=load_trace(side,len(bank))
    ref,exact,project=b.get_reader(side)
    g=load(origin/"final.pt",ActionN5("AF0")).cuda().eval().requires_grad_(False)
    width=16 if side=="lora" else 96
    count=1 if smoke else STEPS[side]
    total=count*width
    data=dict(meta=meta(side,src,origin),ids=torch.empty(total,dtype=torch.long),dose=torch.empty(total,2))
    start=time.monotonic()
    with torch.no_grad():
        for j in range(count):
            ids,x,y,s,offset,trace=sample(bank,mates,nL,None,width//2,side)
            z=g(y)
            before,after=project(y),project(z)
            if j==0:
                for name in ("raw","restored"):
                    data[name]=torch.empty((total,*before.shape[1:]),dtype=before.dtype)
                for k,v in ((11,s),(12,y-s)):
                    torch.testing.assert_close(trace[...,k],power(v).reshape(len(y),-1,64).mean(-1),
                                               rtol=2e-5,atol=2e-6)
            sl=slice(j*width,(j+1)*width)
            data["ids"][sl]=torch.tensor(ids.tolist(),dtype=torch.long)
            data["raw"][sl].copy_(before)
            data["restored"][sl].copy_(after)
            data["dose"][sl].copy_(trace[...,11:13].mean(1))
            if j in (0,9) or (j+1)%1000==0:
                print("PREPARE",side,j+1,count,round(time.monotonic()-start,2),flush=True)
    if smoke:
        train(side,"ST4",None,data)
        return
    validate(data,side,src,origin)
    for name in ("raw","restored","dose"):
        if not all(v.isfinite().all() for v in data[name].split(4096)):
            raise FloatingPointError("Nonfinite student cache")
    data["coverage"]=sample.coverage()
    sample.validate_coverage(data["coverage"])
    data["seconds"]=time.monotonic()-start
    with (b.RUNS/RUN/side/"source.pt").open("xb") as f:
        torch.save(data,f)
    print("SOURCE_CACHED",side,total,data["seconds"],flush=True)


def train(side,arm,folder,smoke_data=None,*,row=None,loader=None,frozen_g=None,seed=SEED):
    row=row or arm
    torch.manual_seed(seed)
    src,origin=joint.origin(side)
    bank=training_bank(side,src)
    labels=get_labels(side,bank)
    nL=b.ROLES[side][0]
    smoke=smoke_data is not None
    if smoke:
        data=smoke_data
    elif loader is not None:
        data=loader(side,src,origin,row)
    else:
        data=torch.load(b.RUNS/RUN/side/"source.pt",map_location="cpu",weights_only=True)
        validate(data,side,src,origin)
    cache=clean.read_cache(side,b.RUNS/clean.RUN/side)
    ref,_,_=b.get_reader(side)
    student=fine_reader(ref,side)
    params=[p for p in student.parameters() if p.requires_grad]
    lr=hyper(arm)
    opt=torch.optim.AdamW(params,lr=lr,fused=True,weight_decay=.0005)
    steps=data["meta"]["steps"]
    width=16 if side=="lora" else 96
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1e-7)
    if arm in MIX:
        packet=mixture(data["raw"],data["restored"],seed)
    else:
        packet=data["raw" if arm in DIRECT else "restored"]
    packet=packet.cuda()
    if "raw" in data:
        data.pop("raw")
    data.pop("restored")
    ids=data["ids"].view(-1,width)
    index=ids.cuda()
    # The hard-view objective consumes only means of the two realized powers.
    dose=data["dose"].view(-1,width,2).cuda() if arm in HARD else None
    accepted=exposure=0
    start=time.monotonic()
    for j in range(1 if smoke else steps):
        local=np.asarray(ids[j].tolist(),dtype=np.int64)
        ground,teacher,h0=(x.index_select(0,index[j]) for x in cache)
        features=packet[j*width:(j+1)*width]
        opt.zero_grad(set_to_none=True)
        loss=student_loss("AF6",student,features,side,ground,teacher,h0,local,labels,nL,
                          alignment=paired_distance if arm in HARD else None,trace=None if dose is None else dose[j])
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite student loss")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if smoke and norm<=0:
            raise ValueError("No student gradient")
        opt.step()
        sched.step()
        keep=teacher.softmax(1).amax(1)>=.95
        accepted+=int(keep.view(2,width//2)[:,width//8:].sum().item())
        exposure+=3*width//4
        if j in (0,9) or (j+1)%400==0:
            print("FIT",side,row,j+1,steps,float(loss.detach()),round(time.monotonic()-start,1),
                  accepted,exposure,flush=True)
    if smoke:
        with torch.no_grad():
            out,_=b.forward(student,features,side)
            if out.shape!=(width,b.CLASSES[side]) or not out.isfinite().all():
                raise ValueError("Bad student output")
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    if frozen_g is None:
        frozen_g=(origin,sum(p.numel() for p in ActionN5("AF0").parameters()),6000+LONG_STEPS[side])
    g_dir,g_params,base_steps=frozen_g
    with (g_dir/"final.pt").open("rb") as old,(folder/"final.pt").open("xb") as new:
        shutil.copyfileobj(old,new)
    export(folder/"reader.pt",student)
    b.save(folder/"coverage.json",data["coverage"])
    b.save(folder/"frozen.json",dict(**data["meta"],stage=row,base_steps=base_steps,
        teacher=True,student_to_g=False,g_updated=False,f_updated=True,feedback_steps=0,
        pseudo_accepted=accepted,pseudo_exposure=exposure,labelled_identity_updates=True,
        params=g_params,trainable=sum(p.numel() for p in params),
        raw_slots=steps*width if arm in DIRECT else steps*width//2 if arm in MIX else 0,
        student_lr=lr,cache_seconds=data["seconds"],peak_MiB=torch.cuda.max_memory_allocated()//2**20,
        seconds=time.monotonic()-start))
    print("FROZEN",side,row,flush=True)


def run(stage,side,arm=None):
    if side not in b.SIDES or (stage not in ("smoke","prepare") and arm not in ARMS):
        raise ValueError("Unknown adaptation row")
    if stage in ("smoke","prepare"):
        return prepare(side,smoke=stage=="smoke")
    folder=b.RUNS/RUN/side/arm
    if stage=="train":
        train(side,arm,folder)
    elif stage=="predict":
        src,origin=joint.origin(side)
        state=b.read(folder/"frozen.json")
        expected=dict(**meta(side,src,origin),stage=arm,g_updated=False,f_updated=True,student_lr=hyper(arm))
        if any(state[k]!=v for k,v in expected.items()):
            raise ValueError("Incompatible student")
        g=load(folder/"final.pt",ActionN5("AF0")).cuda().eval().requires_grad_(False)
        predict_native(side,arm,folder,g,reader_path=folder/"reader.pt")
    elif stage=="score" and side=="wisig":
        from score import score
        score(folder,side,arm)
    else:
        raise ValueError("Independent LoRa scoring only")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        joint.N5_RUN=WISIG_PARENT
    run(*sys.argv[1:])
