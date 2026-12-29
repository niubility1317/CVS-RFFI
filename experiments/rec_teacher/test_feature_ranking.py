"""Check the sign and masking of rank gradients and actual PGT2 deployment, query-free."""
import sys
from types import SimpleNamespace
import torch

from common import BATCHES,CYCLE,FIELD_RUN,K,N,PREVIOUS,RUN,SIDE,source
from stacked import (ARMS,A,FOLDS,READER,RADIOS,Portfolio,Gate,check_field,choose_transfer,
                     fold_edits,targets)
from inherited import PARENTS
from choice_eval import shared_batch
from choice_fit import optimize,optimizer
from choice_jobs import matrix
from feature_ranking import pair_loss
from test_rec import reject


def test(folder,weight):
    torch.set_num_threads(2)
    torch.manual_seed(124)
    assert CYCLE==10 and ("stack-"+SIDE) in PREVIOUS and ("rxout-"+SIDE) in FIELD_RUN
    assert source(SIDE,"ALL").parts[-2:]==("cycle10",SIDE)
    n=N[SIDE]
    s=torch.zeros(1,2,requires_grad=True)
    w=torch.ones(1)
    same=torch.tensor([[[1.,.2],[1.,.05]]])
    opp=torch.tensor([[[1.,.2],[0.,.05]]])
    def grad(variant,aux,weights=w):
        return torch.autograd.grad(pair_loss(variant,s,aux,weights),s)[0][0,0]
    assert grad("TIE",same)>0 and grad("RANK",same)==0
    assert grad("FEATURE",opp)>0 and grad("RANK",opp)<0
    assert grad("HYBRID",opp)<0 and grad("HYBRID",opp,w/9)>0
    assert grad("WAVE",opp,w/9)>0
    assert grad("TIE",torch.ones_like(same))==0
    idx=torch.arange(5).repeat_interleave(4)
    fields={a:(lambda t,j=i:torch.ones_like(t[0])*(j+1)*.002) for i,a in enumerate(FOLDS)}
    counts=[BATCHES[SIDE]*48]*5
    counts[0]=0
    d=dict(run=FIELD_RUN,side=SIDE,cycle=8,arm="XA",parent=str(PARENTS[SIDE]/"final.pt"),
           step=6*BATCHES[SIDE],fields={"XA":{}},physical_counts={"XA":counts})
    c=dict(run=FIELD_RUN,side=SIDE,arm="XA",reader=READER,receiver_order=RADIOS,
           excluded_rx=RADIOS[0],u_tx_reads=0,query_reads=0)
    cfg=dict(source=c,physical_counts=counts,query_reads=0)
    check_field("XA",cfg,d)
    reject(lambda:check_field("XA",cfg,dict(d,run=PREVIOUS)))
    reject(lambda:check_field("XA",cfg,dict(d,side="other")))
    reject(lambda:check_field("XA",dict(cfg,source=dict(c,u_tx_reads=1)),d))
    sys.path.insert(0,folder)
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    import stable_echo
    stable_echo.bind()
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"),strict=True)
    def proxy(z):
        return z.real[:,:K[SIDE]],z.real[:,:24]
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render,
                        decide=lambda m,y,t:proxy(y)[0].argmax(-1))
    port=Portfolio.__new__(Portfolio)
    port.api,port.base,port.update,port.guide,port.folds=api,base,fields["XA"],proxy,fields
    y=torch.randn(20,n,dtype=torch.complex64)
    parts,q=port.parts(y)
    delta=fold_edits(fields,parts,idx,5)
    waves,feat,p,h=port.features(parts,q,delta,return_embedding=True)
    torch.testing.assert_close(waves[:,0],base(y))
    torch.testing.assert_close(delta[:,0].real,(idx+1)*.002)
    labels,weights,rx=targets(p,torch.tensor([0,-1,1,-1,-1]),torch.arange(5))
    dist=(1-torch.nn.functional.cosine_similarity(h,h[::4,1].repeat_interleave(4,0)[:,None],dim=-1)).clamp(0,2)
    assert dist[::4,1].max()<1.e-5
    aux=torch.stack((labels[:,:,0],dist),-1)
    gates={a:Gate(a) for a in ARMS}
    assert torch.isfinite(optimize(gates,optimizer(gates),(feat,aux,weights,rx))).all()
    scores,_=shared_batch(api,[(i,None,lambda x:x) for i in range(3)],port,gates,y[:3])
    assert scores.shape==(3,len(ARMS)+1,3)
    for g in gates.values():
        assert torch.equal(g(feat,p)[:1],g(feat[:1],p[:1]))
    v={a:dict(six=.01,worst_rx=0.,open=0.,clean=0.) for a in ARMS}
    assert choose_transfer(v,{a:dict(t,open=-.1) for a,t in v.items()})=="PARENT"
    tasks=list(matrix())
    assert len(tasks)==23 and {j[2] for j in tasks if j[0]=="score"}==set(ARMS)
    print("PASS",SIDE,len(tasks),ARMS)


if __name__=="__main__":
    test(*sys.argv[1:])
