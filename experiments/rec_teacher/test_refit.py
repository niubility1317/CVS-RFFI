"""No query, isolated per dataset. Regress role masks, renewal gradients and readout identity."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from common import REFIT, CYCLE, N, K, FIELD_RUN, RUN, SIDE, BATCHES, PREVIOUS, source
from receiver_fit import keep_batch
from periodic import Field,stages
from choice_jobs import matrix
from choice_eval import shared_batch
from refit import ARMS,FITS,Portfolio,Renew,outputs,exposures,lineage,ORDER
from refit_loss import fraction,objective
from test_rec import reject
from inherited import PARENTS


def test(folder,weight):
    torch.set_num_threads(2)
    torch.manual_seed(67)
    assert REFIT and CYCLE==16 and ("reliable-"+SIDE) in PREVIOUS and ("rxout-"+SIDE) in FIELD_RUN
    assert source(SIDE,"ALL").parts[-2:]==("cycle16",SIDE)
    reject(lambda:source("lora" if SIDE=="wisig" else "wisig","ALL"))
    tasks=list(matrix())
    assert len(tasks)==23 and {v[2] for v in tasks if v[0]=="fit"}==set(FITS)
    assert {v[2] for v in tasks if v[0]=="score"}==set(ARMS)
    assert all(v[3]==["merge-"+SIDE+"-ALL"] for v in tasks if v[0]=="score")
    cpu=[torch.arange(120)[:,None],torch.arange(40)[:,None],torch.arange(120),
         torch.tensor([0,0,1,1]+[-1]*36),torch.arange(40)%5,None,torch.zeros(40),torch.zeros(40)]
    for i,key in enumerate(FITS[1:]):
        y,x,_,_,seen,_=keep_batch(cpu,key)
        assert not seen[i] and not (x%5==i).any() and torch.equal(y.reshape(-1,3)//3,x.expand(-1,3))
    state=dict(run=RUN,side=SIDE,arm="XA",cycle=CYCLE,field_run=FIELD_RUN,parent=str(PARENTS[SIDE]/"final.pt"),
               counts=exposures("XA"),step=BATCHES[SIDE]*6)
    cfg=dict(state,query_reads=0,u_tx_reads=0,excluded_rx=1 if SIDE=="wisig" else 0)
    f=dict(state,query_reads=0,source=cfg)
    lineage("XA",state,f)
    for bad in (dict(side="other"),dict(field_run=PREVIOUS),dict(counts=exposures("XB")),dict(step=1)):
        reject(lambda:lineage("XA",dict(state,**bad),f))
    reject(lambda:lineage("XA",state,dict(f,source=dict(cfg,u_tx_reads=1))))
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
    x=torch.randn(2,n,dtype=torch.complex64)
    obs=x[:,None]+.1*torch.randn(2,4,n,dtype=torch.complex64)
    inp=obs.flatten(0,1)
    parts=stages(api,base,inp)
    net=Renew(Field("PEER"))
    torch.nn.init.normal_(net.field.head[-1].weight,std=.015)
    opt=torch.optim.AdamW(net.parameters(),lr=.00001)
    def guide(v):
        return v.real[:,:K[SIDE]],torch.view_as_real(v[:,:32]).flatten(1)
    for tx in (torch.tensor([-1,-1]),torch.tensor([1,-1])):
        opt.zero_grad(set_to_none=True)
        loss,stats=objective(net,parts,x,tx,torch.tensor([0,2]),torch.tensor([1,-1]),guide)
        assert torch.isfinite(stats).all() and (stats[5]>0)==bool((tx>=0).any())
        loss.backward()
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
        opt.step()
    old=Field("PEER").eval()
    port=Portfolio(api,base,{k:old for k in FITS},{k:net.eval() for k in FITS})
    z=port(inp)[0]
    torch.testing.assert_close(z[:,0],base(inp))
    for a,i in zip(ARMS,ORDER):
        torch.testing.assert_close(port.single(a,inp[:1]),z[:1,i],atol=.0001,rtol=.0001)
    assert fraction(x,torch.zeros_like(x),2*x).sub(.5).abs().max()<1.e-5
    with patch("evaluation.FAST_LORA",False):
        pred,ix=shared_batch(api,[(i,None,lambda x:x) for i in range(3)],port,outputs(),inp[:2])
    assert pred.shape==(2,7,3) and ix[0].tolist()==[0,*ORDER]
    reject(lambda:port.single("RENEW",inp[:1,:-1]))
    print("PASS",SIDE,CYCLE,FITS,ARMS,len(tasks))


if __name__=="__main__":
    test(*sys.argv[1:])
