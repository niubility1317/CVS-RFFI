"""Verify feature isolation and fold independence using only CPU and synthetic IQ."""
import sys
from copy import deepcopy
from types import SimpleNamespace
import torch

from common import BATCHES, CROSSFIT, CYCLE, K, N, SIDE, source
from choice_eval import shared_batch
from choice_fit import optimizer,optimize
from choice_jobs import matrix
from crossfit import A,ACTIONS,ARMS,D,Gate,Portfolio,labels_for
from test_rec import reject


def exercise(folder,weight,cycle=14):
    torch.manual_seed(421)
    torch.set_num_threads(2)
    assert CROSSFIT and CYCLE==cycle and len(ACTIONS)==A==9
    assert source(SIDE,"ALL").parts[-2:]==(f"cycle{cycle}",SIDE)
    reject(lambda:source("wisig" if SIDE=="lora" else "lora","ALL"))
    from validation import episodes
    import numpy as np
    label=np.tile(np.arange(4),25)
    receiver=np.repeat(np.arange(5),20)
    proto=torch.eye(4)[label]
    # Each held policy applies a different feature coordinate permutation.
    folds=torch.stack([proto.roll(k,1) for k in range(5)])
    mixed=folds[torch.as_tensor(receiver),torch.arange(len(label))]
    good=episodes(mixed,label,receiver,open_stats=True,fold_embeddings=folds)
    assert good["proxy_auc"]==good["proxy_oscr"]==1.
    assert episodes(mixed,label,receiver,open_stats=True)["proxy_oscr"]<1.
    reject(lambda:episodes(mixed,label,receiver,fold_embeddings=folds[:4]))
    tasks=list(matrix())
    assert len(tasks)==23 and all(t[3]==["merge-"+SIDE+"-ALL"] for t in tasks if t[0]=="score")
    sys.path.insert(0,folder)
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    import stable_echo
    stable_echo.bind()
    n=N[SIDE]
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"),strict=True)
    def reader(z):
        return z.real[:,:K[SIDE]],z.real[:,:24]
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render,decide=lambda m,y,t:reader(y)[0].argmax(-1))
    port=Portfolio.__new__(Portfolio)
    port.api,port.base,port.exact,port.guide=api,base,reader,reader
    y=torch.randn(40,n,dtype=torch.complex64)
    z,x,p,h=port.extract(y,True)
    assert z.shape==(40,9,n) and x.shape==(40,A,D) and torch.isfinite(x).all()
    torch.testing.assert_close(z[:,0],base(y))
    torch.testing.assert_close(port(y[:1])[0],z[:1],atol=1e-4,rtol=1e-4)
    tx=torch.tensor([0,0,1,1,-1,-1,-1,-1,-1,-1])
    rx=torch.arange(5).repeat(2)
    labels,w,g=labels_for(p,h,tx,rx)
    assert (w==1).sum()==16
    gates={a:Gate(a) for a in ARMS}
    for a,gate in gates.items():
        before=deepcopy(gate)
        x2=x.clone()
        y2=labels.clone()
        # Perturb only records that must have zero influence in fold 2.
        x2[g==2]=10*torch.randn_like(x2[g==2])
        y2[g==2]=torch.rand_like(y2[g==2])
        gate.loss(x,labels,w,g).backward()
        before.loss(x2,y2,w,g).backward()
        for left,right in zip(gate.nets[3].parameters(),before.nets[3].parameters()):
            assert torch.equal(left.grad,right.grad)
        assert any(not torch.equal(l.grad,r.grad) for l,r in zip(gate.nets[0].parameters(),before.nets[0].parameters()))
        assert not gate.exposure[3,2] and gate.exposure[0,2]==8
        reject(gate.verify_exposure)
        reject(lambda:gate.excluded(x,g+1))
    assert torch.isfinite(optimize(gates,optimizer(gates),(x,labels,w,g))).all()
    for gate in gates.values():
        assert torch.equal(gate(x,p)[:1],gate(x[:1],p[:1]))
        assert torch.equal(gate.excluded(x,g)[g==1],gate.nets[2](x[g==1]).argmax(1))
        gate.exposure.fill_(6*BATCHES[SIDE]*32)
        gate.exposure[1:].fill_diagonal_(0)
        gate.verify_exposure()
    from unittest.mock import patch
    # Synthetic encoders are not the archived E112 closure. Its real path runs in smoke.
    with patch("evaluation.FAST_LORA",False):
        got,_=shared_batch(api,[(i,None,lambda x:x) for i in range(3)],port,gates,y[:3])
    assert got.shape==(3,7,3)
    print("PASS",SIDE,CYCLE,len(tasks),ARMS)


if __name__=="__main__":
    exercise(*sys.argv[1:])
