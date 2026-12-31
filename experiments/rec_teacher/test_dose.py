"""No-query, per-side aperture, fold noninterference, mask and deployment regressions."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from choice_eval import shared_batch
from choice_jobs import matrix
from common import BATCHES,CYCLE,DOSE,FIELD_RUN,K,N,PREVIOUS,RUN,SIDE,source
from dose import ARMS,DIM,FITS,SEED,Portfolio,check_coef,dictionary,outputs
from dose_fit import allocate,projection,solve,update
from inherited import PARENTS
from periodic import Field
from refit import Renew,exposures,lineage
from test_rec import reject


@torch.no_grad()
def test(folder,weight):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    assert DOSE and CYCLE==17 and ("refit-"+SIDE) in PREVIOUS and ("rxout-"+SIDE) in FIELD_RUN
    assert source(SIDE,"ALL").parts[-2:]==("cycle17",SIDE)
    reject(lambda:source("lora" if SIDE=="wisig" else "wisig","ALL"))
    tasks=list(matrix())
    assert len(tasks)==23 and len([v for v in tasks if v[0]=="cache"])==6
    assert {v[2] for v in tasks if v[0]=="score"}==set(ARMS)
    assert all(v[3]==["merge-"+SIDE+"-ALL"] for v in tasks if v[0]=="score")
    assert all(v[3]==["fit-"+SIDE+"-GATES"] for v in tasks if v[0]=="predict")
    prior=dict(run=PREVIOUS,side=SIDE,cycle=16,arm="XA",parent=str(PARENTS[SIDE]/"final.pt"),
               field_run=FIELD_RUN,counts=exposures("XA"),step=6*BATCHES[SIDE])
    cfg=dict(prior,query_reads=0,u_tx_reads=0,excluded_rx=1 if SIDE=="wisig" else 0)
    f=dict(prior,query_reads=0,source=cfg)
    lineage("XA",prior,f,PREVIOUS,16)
    reject(lambda:lineage("XA",prior,f,RUN,17))
    reject(lambda:lineage("XB",prior,f,PREVIOUS,16))
    sys.path.insert(0,folder)
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    import stable_echo
    stable_echo.bind()
    n=N[SIDE]
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"),strict=True)
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render,
                        decide=lambda m,y,t:y.real[:,:K[SIDE]].argmax(-1))
    def guide(v):
        return v.real[:,:K[SIDE]],torch.view_as_real(v[:,:32]).flatten(1)
    x=torch.randn(5,n,dtype=torch.complex64)
    y=x[:,None]+.1*torch.randn(5,3,n,dtype=torch.complex64)
    perm=torch.randperm(15)
    rx=torch.arange(5)
    net=Renew(Field("PEER")).eval()
    torch.nn.init.normal_(net.field.head[-1].weight,std=.015)
    port=Portfolio(api,base,{k:net for k in FITS},{},dictionary("cpu"))
    moments=allocate("cpu")
    data=[y.flatten(0,1)[perm],x,perm.argsort(),torch.tensor([1,-1,-1,-1,-1]),rx]
    update(port,guide,data,moments)
    assert moments[:,0,0].tolist()==[20,16,16,16,16,16]
    y[0]*=3j
    other=allocate("cpu")
    update(port,guide,[y.flatten(0,1)[perm],x,perm.argsort(),torch.full((5,),-1),rx],other)
    torch.testing.assert_close(moments[1],other[1],rtol=0,atol=1.e-8)
    assert (moments[0]-other[0]).abs().max()>.01
    reject(lambda:solve(allocate("cpu")))
    port.coef=solve(moments)
    arm=ARMS[0]
    state=dict(run=RUN,side=SIDE,cycle=CYCLE,arm=arm,previous=PREVIOUS,seed=SEED,step=6*BATCHES[SIDE],
               parent=str(PARENTS[SIDE]/"final.pt"),coef={k:port.coef[k][arm] for k in FITS},
               counts={k:exposures(k) for k in FITS},u_tx_reads=0,query_reads=0)
    check_coef(state,arm)
    for bad in (dict(side="other"),dict(seed=0),dict(query_reads=1),dict(u_tx_reads=1),
                dict(counts=dict(state["counts"],XA=exposures("XB")))):
        reject(lambda:check_coef(dict(state,**bad),arm))
    z=port(x)[0]
    torch.testing.assert_close(z[:,0],base(x))
    held=port.heldout(x,rx)[0]
    for j,k in enumerate(FITS[1:]):
        torch.testing.assert_close(held[j:j+1],port.panels(x[j:j+1],k))
    for i,a in enumerate(ARMS,5):
        torch.testing.assert_close(port.single(a,x[:1]),z[:1,i],atol=.0001,rtol=.0001)
    torch.testing.assert_close(projection(x,torch.zeros_like(x),2*x),torch.full((5,),.5))
    with patch("evaluation.FAST_LORA",False):
        pred,ix=shared_batch(api,[(i,None,lambda u:u) for i in range(3)],port,outputs(),x[:2])
    assert pred.shape==(2,7,3) and ix[0].tolist()==[0,*range(5,11)]
    reject(lambda:port.single(arm,x[:1,:-1]))
    print("PASS",SIDE,CYCLE,DIM,ARMS,len(tasks))


if __name__=="__main__":
    test(*sys.argv[1:])
