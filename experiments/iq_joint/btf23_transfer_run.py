"""Second intermediate stage from the unique paired BTF23 winner."""
import sys
import time

import torch

import bindings as b
import btf23_transfer as q
import rca5_field_bridge_run as parent
import rca5_gain_bridge_run as routine
from fit import export,load,policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size

ROOT = b.RUNS/"20261222-phase1-btf23-tc-transfer-wisig-lora-m48-r01"
bank = routine.bank
COUNTS = [9566612,9365460,9221780,8789780,8588628,8444948,7739934,7538782,7395102,7351518,7150366,7006686,7488103,7286951,7143271,6711271,6510119,6366439,5661425,5460273,5316593,5273009,5071857,4928177]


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
    net = load(dest/"final.pt",q.Transfer(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(net).items()):
        raise ValueError("Incorrect deployment size")
    return net


@torch.no_grad()
def prepare(side):
    ids = bank.bank.r.bank.ids_for(side)
    assigned = torch.cat([bank.packet_ids(j,ids) for j in range(16)])
    if assigned.unique().numel()!=4800 or assigned.min()<b.ROLES[side][0]:
        raise ValueError("Invalid U assignment")
    teacher = parent.restore(side,q.PARENT)
    if size(teacher)["parameters"]!=9652820 or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Invalid BTF23 teacher")
    weights = {k:v.clone() for k,v in teacher.state_dict().items()}
    teacher.cuda()
    x,_,_ = bank.source_waves(side,8,ids)
    probe = x[:4].cuda()
    sample = q.calibrate(teacher,[probe])
    for group in (0,7):
        nets = {k:q.Transfer(k,b.N[side],weights,sample).cuda() for k in q.group_keys(group)}
        out = q.grouped(nets,probe)
        for k,net in nets.items():
            torch.testing.assert_close(out[k],net(probe),atol=.0001,rtol=.0001)
            torch.testing.assert_close(out[k][:1],net(probe[:1]),atol=.001,rtol=.001)
            if size(net)["parameters"]!=signature(side,k)["parameters"]:
                raise ValueError("Bad transfer size")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,q.PARENT,flush=True)
    del x,nets,net,out,sample,probe
    def batches():
        for j in range(16):
            y,_,physical = bank.source_waves(side,j,ids)
            if len(y)!=3900 or not torch.equal(physical,bank.packet_ids(j,ids)):
                raise ValueError("Invalid calibration sample order")
            for a in y.split(24 if side=="lora" else 96):
                yield a.cuda()
            print("CALIBRATE",side,j+1,flush=True)
    start = time.monotonic()
    fit = q.calibrate(teacher,batches())
    dest = ROOT/side
    with (dest/"projection.pt").open("xb") as stream:
        torch.save(dict(**fit,side=side,parent=str(teacher_path(side))),stream)
    b.save(dest/"source.json",dict(side=side,teacher=str(teacher_path(side)),new_steps=0,
           target_reads=0,U_label_reads=0,packets=4800,source_observations=62400,
           seconds=time.monotonic()-start,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


def freeze(side,group):
    fit = torch.load(str(ROOT/side/"projection.pt"),map_location="cpu",weights_only=True)
    if fit["side"]!=side or fit["parent"]!=str(teacher_path(side)):
        raise ValueError("Incompatible source fit")
    src = parent.restore(side,q.PARENT)
    original = b.read(teacher_path(side).parent/"frozen.json")
    for k in q.group_keys(group):
        start = time.monotonic()
        net = q.Transfer(k,b.N[side],src.state_dict(),fit)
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
        return 5500 if side=="lora" else 4000
    return 5600 if side=="lora" else 4100


def tasks():
    return routine.tasks(root=ROOT,recipe=q)


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        if stage=="fit":
            return [None] if sum(g is None for _,g,_,_ in running.values())<3 else []
        choices = routine.bank.gpu_choices(job,running,budget=required,priority=routine,
                                          other_queues=(routine.prior.base.concurrent,),defer_pending=False)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),48,"btf23_transfer_run.py","btf23_transfer_run.py",set,Capacity())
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
