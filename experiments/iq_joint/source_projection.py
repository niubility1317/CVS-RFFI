"""Source-only diagnostic. Coefficients use hidden references, never test or deployed inputs."""
from pathlib import Path
import sys
import torch
import numpy as np
import bindings as b
from bench_profile import get_model
from fit import policy
from iq_inverse import power
from graph_fit import RUN


def fit_corrections(a,basis,r,fit):
    # r is the reference minus N5's current complete output.
    def inner(x,y):
        return (x[...,fit].conj()*y[...,fit]).mean(-1,keepdim=True)
    aa = inner(a,a).real
    bb = inner(basis,basis).real
    ab = inner(a,basis)
    u = inner(a,r)
    v = inner(basis,r)
    reg = .01*(aa+bb)+1e-9
    direction = a-basis
    mix = (inner(direction,r+a).real/(inner(direction,direction).real+1e-9)).clamp(0,1)
    joint = a+basis
    scale = inner(joint,r).real/(inner(joint,joint).real+reg)
    yield "convex",mix*direction-a
    yield "shared",scale*joint
    for name,c,x,y in (("real",ab.real,u.real,v.real),("complex",ab,u,v)):
        det = ((aa+reg)*(bb+reg)-c.abs().square()).clamp_min(1e-18)
        p = ((bb+reg)*x-c*y)/det
        q = ((aa+reg)*y-c.conj()*x)/det
        yield name,p*a+q*basis


def diagnose(a,basis,residual,width):
    a,basis,r = [t.reshape(-1,width) for t in (a,basis,residual)]
    result = {"original":power(r).mean()}
    full = slice(None)
    for split,masks in (("fit",[full]),("alternating",[slice(0,None,2),slice(1,None,2)]),
                        ("halves",[slice(0,width//2),slice(width//2,None)])):
        for i,ids in enumerate(masks):
            test = masks[-i-1]
            for name,d in fit_corrections(a,basis,r,ids):
                key = split+"_"+name
                result[key] = result.get(key,0)+power((r-d)[...,test]).mean()/len(masks)
    return {k:float(v) for k,v in result.items()}


@torch.inference_mode()
def run(root,side):
    folder = root/RUN/"source_diagnostic"
    saved = np.load(folder/(side+"-held.npy"),mmap_mode="r",allow_pickle=False)
    if saved.shape!=(6,300,2,b.N[side]) or saved.dtype!=np.complex64:
        raise ValueError("Invalid held set")
    model = get_model(root,side,"N5")
    rows = {}
    for view,waves in zip(b.VIEWS[1:],saved,strict=True):
        groups = []
        for chunk in torch.from_numpy(waves.copy()).cuda().split(16):
            y,target = chunk.unbind(1)
            current,_,_,(base,left,right) = model.training_parts(y)
            groups.append(torch.stack([left-base,right-base,target-current]))
        a,second,r = torch.cat(groups,dim=1)
        rows[view] = {n:diagnose(a,second,r,n) for n in (16,64,256)}
    if not all(np.isfinite(value) for v in rows.values() for row in v.values() for value in row.values()):
        raise FloatingPointError("Invalid projection")
    b.save(folder/(side+"-project.json"),rows)


if __name__=="__main__":
    policy()
    for side in ("wisig","lora"):
        run(Path(sys.argv[1]),side)
