"""Parallel second transition using the same BTF23 population moments."""
import sys
import time

import torch

import bindings as b
import btf23_factor as q
import btf23_transfer_run as calibration
import bridge_student_run as concurrent
import rca5_field_bridge_run as parent
import rca5_gain_bridge_run as routine
from fit import export,load,policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size

ROOT = b.RUNS/"20261222-phase1-btf23-factor-wisig-lora-m48-r01"
bank = routine.bank
COUNTS = [8990996,8876052,8789844,8501780,8386836,8300628,8076884,7961940,7875732,7772180,7657236,7571028,8827156,8712212,8626004,8272404,8157460,8071252,7781972,7667028,7580820,7444500,7329556,7243348]


def teacher_path(side):
    return parent.ROOT/side/q.PARENT/"final.pt"


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong transfer model or dataset")
    return dict(side=side,key=k,parent=str(teacher_path(side)),parent_key=q.PARENT,
                recipe=list(q.CONFIG[k]),seed=2026122201,steps=4800,new_steps=0,
                packets=4800,source_observations=62400,U_label_reads=0,target_reads=0,
                f_updated=False,parameters=COUNTS[q.KEYS.index(k)])


def validate(side,k,obj):
    if any(obj.get(t)!=v for t,v in signature(side,k).items()):
        raise ValueError("Wrong BTF23 teacher, calibration or pruning setting")


def restore(side,k):
    dest = ROOT/side/k
    meta = b.read(dest/"frozen.json")
    validate(side,k,meta)
    if meta["file_bytes"]!=(dest/"final.pt").stat().st_size:
        raise ValueError("Incomplete transfer export")
    net = load(dest/"final.pt",q.Factor(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(net).items()):
        raise ValueError("Incorrect deployment size")
    return net


def statistics(side):
    path = calibration.ROOT/side
    source = b.read(path/"source.json")
    if (source["side"]!=side or source["teacher"]!=str(teacher_path(side))
            or source["target_reads"] or source["U_label_reads"] or source["packets"]!=4800
            or source["source_observations"]!=62400):
        raise ValueError("Wrong source population or teacher")
    fit = torch.load(str(path/"projection.pt"),map_location="cpu",weights_only=True,mmap=True)
    if fit["side"]!=side or fit["parent"]!=source["teacher"]:
        raise ValueError("Wrong population moments")
    return fit


@torch.no_grad()
def prepare(side):
    teacher = parent.restore(side,q.PARENT)
    if size(teacher)["parameters"]!=9652820 or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Invalid BTF23 parent")
    ids = bank.bank.r.bank.ids_for(side)
    x,_,physical = bank.source_waves(side,8,ids)
    if not torch.equal(physical,bank.packet_ids(8,ids)):
        raise ValueError("Wrong source order")
    y = x[:4].cuda()
    fit = statistics(side)
    for g in (0,7):
        models = {k:q.Factor(k,b.N[side],teacher.state_dict(),fit).cuda() for k in q.group_keys(g)}
        out = q.grouped(models,y)
        for k,m in models.items():
            torch.testing.assert_close(out[k],m(y),atol=.0001,rtol=.0001)
            torch.testing.assert_close(out[k][:1],m(y[:1]),atol=.001,rtol=.001)
            if size(m)["parameters"]!=signature(side,k)["parameters"]:
                raise ValueError("Parameter mismatch")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,q.PARENT,flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=str(teacher_path(side)),new_steps=0,
           target_reads=0,U_label_reads=0,packets=4800,source_observations=62400,
           reused_statistics=str(calibration.ROOT/side/"projection.pt")))


def freeze(side,group):
    fit = statistics(side)
    src = parent.restore(side,q.PARENT)
    original = b.read(teacher_path(side).parent/"frozen.json")
    for k in q.group_keys(group):
        start = time.monotonic()
        net = q.Factor(k,b.N[side],src.state_dict(),fit)
        dest = ROOT/side/k
        dest.mkdir()
        export(dest/"final.pt",net)
        meta = dict(original)
        meta.update(signature(side,k))
        meta.update(**size(net),file_bytes=(dest/"final.pt").stat().st_size,
                    frozen_fit=str(teacher_path(side)),fit_seconds=time.monotonic()-start,peak_MiB=0)
        validate(side,k,meta)
        b.save(dest/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],flush=True)


def required(stage,side):
    if stage=="prepare":
        return 2800 if side=="lora" else 2300
    return 3200 if side=="lora" else 2500


def tasks():
    return routine.tasks(root=ROOT,recipe=q)


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        if stage=="fit":
            return [None] if sum(g is None for _,g,_,_ in running.values())<3 else []
        choices = routine.bank.gpu_choices(job,running,budget=required,priority=concurrent,
                                          other_queues=(routine.prior.base.concurrent,),defer_pending=False)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),48,"btf23_factor_run.py","btf23_factor_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,q.KEYS,controls=("SFX5",))
        elif mode=="fit":
            freeze(side,int(key[1:]))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="predict":
                routine.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore,shared=q.grouped)
            else:
                raise ValueError("Unknown operation")
