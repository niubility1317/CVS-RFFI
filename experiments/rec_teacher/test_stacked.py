"""Out-of-fold routing, gate isolation and source decision checks. No target input."""
import copy
import sys
from types import SimpleNamespace
import torch

from common import BATCHES,CYCLE,K,N,PREVIOUS,RUN,SIDE
from inherited import PARENTS
from stacked import (ARMS,A,D,FOLDS,RADIOS,READER,Gate,Portfolio,choose_transfer,check_field,
                     fold_edits,targets)
from choice_fit import optimizer,optimize,init
from choice_eval import shared_batch
from choice_jobs import matrix
from test_rec import reject


def exercise(folder,weight):
    torch.set_num_threads(2)
    torch.manual_seed(12)
    assert CYCLE==9 and "rxout-"+SIDE+"-m10-r02" in PREVIOUS
    n=N[SIDE]
    k=K[SIDE]
    x=torch.randn(20,n,dtype=torch.complex64)
    idx=torch.arange(5).repeat_interleave(4)
    fields={a:(lambda t,j=i:torch.ones_like(t[0])*(j+1)) for i,a in enumerate(FOLDS)}
    y=fold_edits(fields,(x,),idx,3)
    assert torch.equal(y[:,0].real,idx+1.)
    reject(lambda:fold_edits(fields,(x,),idx+1,4))
    skip=1
    counts=[BATCHES[SIDE]*48]*5
    counts[skip]=0
    c=dict(run=PREVIOUS,side=SIDE,arm="XB",reader=READER,receiver_order=RADIOS,
           excluded_rx=RADIOS[skip],u_tx_reads=0,query_reads=0)
    d=dict(run=PREVIOUS,side=SIDE,cycle=8,arm="XB",parent=str(PARENTS[SIDE]/"final.pt"),
           step=6*BATCHES[SIDE],fields={"XB":{}},physical_counts={"XB":counts})
    cfg=dict(source=c,physical_counts=counts,query_reads=0)
    check_field("XB",cfg,d)
    for bad in (dict(side="other"),dict(cycle=9),dict(run=RUN),dict(fields={"FULL":{}}),
                dict(physical_counts={"XB":[1]*5})):
        reject(lambda:check_field("XB",cfg,dict(d,**bad)))
    reject(lambda:check_field("XB",dict(cfg,source=dict(c,u_tx_reads=1)),d))
    reject(lambda:check_field("XB",dict(cfg,source=dict(c,excluded_rx=None)),d))
    sys.path.insert(0,folder)
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    import stable_echo
    stable_echo.bind()
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    def proxy(z):
        return z.real[:,:k],z.real[:,:23]
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render,
                        decide=lambda m,y,s:proxy(y)[0].argmax(-1))
    port=Portfolio.__new__(Portfolio)
    port.api,port.base,port.update,port.guide,port.folds=api,base,fields["XA"],proxy,fields
    z,features,p=port(x)
    alt,other,q=port.heldout(x,idx)
    assert features.shape==(20,A,D)
    torch.testing.assert_close(z[:,0],base(x))
    torch.testing.assert_close(alt[:,4]-z[:,0],(idx+1)[:,None].expand_as(x).to(x.dtype))
    tx=torch.tensor([0,-1,1,-1,-1])
    rows=[(f,*targets(scores,tx,torch.arange(5))) for f,scores in ((features,p),(other,q))]
    data=[torch.stack(t,1) for t in zip(*rows)]
    gates={a:Gate(a) for a in ARMS}
    for arm,g in gates.items():
        changed=copy.deepcopy(data)
        changed[0][:,int(arm=="INSIDE")]+=7.
        if arm=="LABEL":
            changed[0][data[2][:,1]<1.]+=8.
        torch.testing.assert_close(g.loss(*data),g.loss(*changed))
    assert torch.isfinite(optimize(gates,optimizer(gates),data)).all()
    models=[(i,None,lambda v:v) for i in range(3)]
    pred,actions=shared_batch(api,models,port,gates,x[:4])
    assert pred.shape==(4,7,3)
    for j,a in enumerate(ARMS,1):
        assert torch.equal(gates[a](features[:1],p[:1]),actions[:1,j])
    decision={a:dict(six=.01,clean=0.,worst_rx=0.,open=0.) for a in ARMS}
    bad={a:dict(d,six=-.01) for a,d in decision.items()}
    assert choose_transfer(decision,bad)=="PARENT"
    bad["OUT"]=decision["OUT"]
    assert choose_transfer(decision,bad)=="OUT"
    tasks=list(matrix())
    assert len(tasks)==23 and {j[2] for j in tasks if j[0]=="score"}==set(ARMS)
    assert all(j[3]==[f"merge-{SIDE}-ALL"] for j in tasks if j[0]=="score")
    print("PASS",SIDE,ARMS,len(tasks))


if __name__=="__main__":
    exercise(*sys.argv[1:])
