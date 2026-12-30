"""One-side, query-free regression test using the actual same-side PGT2 state."""
import sys
from types import SimpleNamespace
import numpy as np
import torch
from anchor import proxy_stats, relations, ranking_loss
from common import ANCHOR, BATCHES, CYCLE, FIELD_RUN, K, N, PREVIOUS, RUN, SIDE, source
from stacked import ARMS, FOLDS, Portfolio, Gate, choose_transfer, fold_edits, targets
from choice_eval import shared_batch
from choice_fit import optimize, optimizer
from choice_jobs import matrix
from feature_ranking import pair_loss
from test_rec import reject
from validation import episodes


def exercise(folder, weight):
    torch.set_num_threads(2)
    torch.manual_seed(181)
    assert ANCHOR and CYCLE==11 and PREVIOUS.endswith("rank-"+SIDE+"-m6-r01")
    assert ("rxout-"+SIDE) in FIELD_RUN and ("anchor-"+SIDE) in RUN
    assert source(SIDE,"ALL").parts[-2:]==("cycle11",SIDE)
    tasks=list(matrix())
    assert len(tasks)==23 and {j[2] for j in tasks if j[0]=="score"}==set(ARMS)
    assert all(j[3]==["merge-"+SIDE+"-ALL"] for j in tasks if j[0]=="score")
    other="lora" if SIDE=="wisig" else "wisig"
    reject(lambda:source(other,"ALL"))
    tx=torch.tensor([1,0,-1,1,0,-1])
    rx=torch.tensor([0,0,0,1,1,2])
    h=torch.eye(3)[tx].repeat_interleave(4,0)[:,None].repeat(1,5,1)
    h[1,4]=torch.tensor([1.,0.,0.])
    rel=relations(h,tx,rx)
    assert rel[1,4,0]==1 and rel[1,4,1]==1 and rel[1,1,1]==0
    assert torch.count_nonzero(rel[tx.repeat_interleave(4)<0,:,:2])==0
    reject(lambda:relations(h,tx.clamp_min(0),rx))
    reject(lambda:relations(h,tx,torch.zeros_like(rx)))
    t=proxy_stats(torch.tensor([.1,.2,.3]),torch.tensor([True,False,True]),torch.tensor([.2,.4]))
    assert abs(t["proxy_auc"]-.75)<1e-6 and abs(t["proxy_oscr"]-.5)<1e-6
    labels=np.tile(np.arange(4),15)
    groups=np.repeat(np.arange(3),20)
    e=episodes(torch.eye(4)[labels],labels,groups,open_stats=True)
    assert e["proxy_auc"]==e["proxy_oscr"]==e["proxy_car"]==1. and e["proxy_far"]==0.
    example={a:dict(six=.01,clean=0.,worst_rx=0.,open=0.,proxy_auc=0.,proxy_oscr=.02) for a in ARMS}
    for k in ("proxy_auc","proxy_oscr","open","six"):
        bad={a:dict(v,**{k:-.0001}) for a,v in example.items()}
        assert choose_transfer(example,bad)==choose_transfer(bad,example)=="PARENT"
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
    fields={a:(lambda t,j=i:torch.ones_like(t[0])*(j+1)*.002) for i,a in enumerate(FOLDS)}
    port=Portfolio.__new__(Portfolio)
    port.api,port.base,port.update,port.guide,port.folds=api,base,fields["XA"],reader,fields
    y=torch.randn(len(tx)*4,n,dtype=torch.complex64)
    parts,q=port.parts(y)
    delta=fold_edits(fields,parts,rx.repeat_interleave(4),5)
    z,feat,p,h=port.features(parts,q,delta,return_embedding=True)
    torch.testing.assert_close(z[:,0],base(y))
    labels,w,groups=targets(p,tx,rx)
    aux=torch.cat((labels[:,:,:1],relations(h,tx,rx)),dim=2)
    scores=torch.randn_like(aux[:,:,0])
    torch.testing.assert_close(ranking_loss("RANK",scores,aux,w),pair_loss("RANK",scores,aux[:,:,:2],w))
    gates={a:Gate(a) for a in ARMS}
    assert torch.isfinite(optimize(gates,optimizer(gates),(feat,aux,w,groups))).all()
    pred,_=shared_batch(api,[(i,None,lambda x:x) for i in range(3)],port,gates,y[:3])
    assert pred.shape==(3,len(ARMS)+1,3)
    for gate in gates.values():
        assert torch.equal(gate(feat,p)[:1],gate(feat[:1],p[:1]))
    print("PASS",SIDE,CYCLE,BATCHES[SIDE],ARMS,len(tasks))


if __name__=="__main__":
    exercise(*sys.argv[1:])
