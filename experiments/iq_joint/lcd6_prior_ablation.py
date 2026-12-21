"""Evaluate the two missing TC1 prior terms separately while sharing all editor features."""
import sys
import torch
from torch import nn
import bindings as b
import lcd6_shared as m
import lcd6_shared_run as train
from panel import LCD6_PRIOR_ARMS as KEYS
from fit import load, export, policy
from lcf_prune_run import stats
from lcd6_shared_dispatch import dispatch

ROOT = b.RUNS / "20261221-phase1-lcd6-single-prior-wisig-lora-m8-r01"


def config(key):
    if key not in KEYS:
        raise ValueError("Unknown prior intervention")
    return "SFX"+key[-1], "wave" if key[2]=="W" else "modes"


class OnePrior(nn.Module):
    def __init__(self, library, original, key):
        super().__init__()
        self.tc, self.net = library.tc, library.net
        _, name = config(key)
        self.index = 1 if name=="wave" else 2
        self.expert = getattr(original, name)

    def replace(self, y, a, logits, terms):
        clean, _, shift = logits.softmax(1).split(1,1)
        aligned, q = m.phase_tie(a, self.expert(y), shift)
        result = terms.clone()
        result[:, self.index] = (1-clean)*q*(aligned-a)
        return result

    def forward(self,y):
        prior = self.tc.prior
        a, cp, weights, logits, state = m.retain(prior, y)
        h = self.net.encode(y,a,cp,logits,state)
        terms = self.replace(y,a,logits,self.net.complete(h,a,cp,logits))
        z = m.anchor(self.tc.value,prior.coef,y,a,terms,weights,logits,state)
        changes, _ = self.net.edit(h,y,a,z)
        p = m.orientation(y,z)[0]
        return z, (z+(1-p)*changes[:,0]+p*changes[:,1])[:,None]


def build(key, n, student=None, teacher=None):
    parent, _ = config(key)
    if student is None:
        student = m.build(parent,n)
    if teacher is None:
        teacher = m.Original("LCD6",n)
    prior = teacher.base.parent.library.base.base.unit.spectral.base.prior
    nre = student.base.parent.library.base
    nre.base = OnePrior(nre.base, prior, key)
    return student.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(side, key):
    parent, name = config(key)
    path = train.ROOT/side/parent
    train.validate(side,parent,b.read(path/"frozen.json"))
    net = load(path/"final.pt",m.build(parent,b.N[side]))
    teacher = train.teacher(side)
    net = build(key,b.N[side],net,teacher)
    dest = ROOT/side/key
    dest.mkdir()
    export(dest/"final.pt",net)
    model = load(dest/"final.pt",build(key,b.N[side])).cuda()
    import numpy as np
    y = b.tensor(np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),
                         mmap_mode="r",allow_pickle=False)[:8,0])
    lib = model.base.parent.library.base.base
    original = teacher.base.parent.library.base.base.unit.spectral.base.prior.cuda()
    a, terms, _, logits, _ = original.represent(y, details=True)
    replay = lib.replace(y, a, logits, torch.zeros_like(terms))
    torch.testing.assert_close(replay[:,lib.index],terms[:,lib.index])
    pred = model(y)
    torch.testing.assert_close(pred[:1],model(y[:1]),atol=.001,rtol=.001)
    if not pred.isfinite().all():
        raise FloatingPointError("Invalid intervention")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,key,name,flush=True)
    b.save(dest/"frozen.json",dict(side=side,key=key,source=parent,prior=name,
           parent=str(path/"final.pt"),teacher=str(train.origin(side)/"final.pt"),
           steps=0,target_reads=0,U_label_reads=0,f_updated=False,**stats(model),
           file_bytes=(dest/"final.pt").stat().st_size))
    del original, teacher, net
    train.evaluate(side,key,dest,model)


def tasks():
    jobs = []
    for key in KEYS:
        for side in ("lora","wisig"):
            prefix = side+"-predict-"+key
            jobs.append((prefix,"predict",["predict",side,key],[],[ROOT/side/key/"complete.json"]))
            jobs.append((side+"-score-"+key,"score",["score",side,key],[prefix],[ROOT/side/key/"paired.json"]))
    for side in b.SIDES:
        jobs.append((side+"-score-pairs","score",["score",side,"pairs"],
                     [side+"-score-"+k for k in KEYS],[ROOT/side/"contrasts.json"]))
    return jobs


def occupied():
    return {gpu for _,gpu in b.read(train.ROOT/"state.json")["running"].values() if gpu is not None}


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(KEYS),"lcd6_prior_ablation.py","lcd6_prior_ablation.py",occupied)
    else:
        policy()
        mode,side,key=sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Unknown side")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,KEYS)
        elif mode=="predict":
            if side=="wisig":
                import rx_run
                rx_run.bind()
            evaluate(side,key)
        else:
            raise ValueError("Invalid stage")
