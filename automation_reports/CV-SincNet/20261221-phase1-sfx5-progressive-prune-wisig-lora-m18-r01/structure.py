"""Run with the matching release's experiments/iq_joint directory as the argument."""
import csv
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
import torch
import sfx5_mobile as m
import sfx5_asym as a
import sfx5_observation as o
import sfx5_progressive as prog


def geometry(model):
    return ([(name,type(v),v.extra_repr()) for name,v in model.named_modules()],
            [(name,tuple(v.shape),v.dtype) for name,v in model.named_parameters()])


def build(key,n):
    if key=="SFX5":
        return m.old.build(key,n)
    if key in o.KEYS:
        return o.Observer(key)
    if key in prog.KEYS:
        return prog.skeleton(key)
    return m.Mobile(key,n) if key.startswith("SMD") else a.skeleton(key,n)


def num(net):
    return sum(p.numel() for p in net.parameters())


def compare(key):
    left,right = (build(key,n) for n in (256,8192))
    assert geometry(left)==geometry(right)
    if key.startswith("SMD"):
        p,q = left.encoder,left.edit
        fields = dict(encoder=num(p),editor=num(q)+num(left.corrections),backend=0)
        assert all(m.size(net)["real_scalars"]<1000000 for net in (left,right))
    elif key in o.KEYS or key in prog.KEYS:
        fields = dict(encoder=num(left.base),editor=num(left.edit)+num(left.corrections),backend=0)
        assert m.size(left)["real_scalars"]<1000000
    else:
        lib = a.core(left)
        fields = dict(encoder=num(lib.tc),editor=num(lib.net),backend=num(left)-num(lib))
    assert sum(fields.values())==num(left)
    return dict(version=key,identical_geometry=True,modules=len(list(left.modules())),
                tensors=len(list(left.parameters())),**fields,total=num(left),
                wisig_state_bytes=m.size(left)["state_bytes"],lora_state_bytes=m.size(right)["state_bytes"],
                wisig_scalars=m.size(left)["real_scalars"],lora_scalars=m.size(right)["real_scalars"])


if __name__=="__main__":
    torch.set_num_threads(2)
    rows = [compare(k) for k in (*o.KEYS,*prog.KEYS)]
    with Path(__file__).with_name("structure.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
