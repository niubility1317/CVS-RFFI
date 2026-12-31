"""No query, isolated per dataset. Regress role masks, renewal gradients and readout identity."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from common import METRIC, REFIT, CYCLE, N, K, FIELD_RUN, RUN, SIDE, BATCHES, PREVIOUS, source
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
    assert REFIT and CYCLE==(18 if METRIC else 16) and ("rxout-"+SIDE) in FIELD_RUN
    assert (("dose-" if METRIC else "reliable-")+SIDE) in PREVIOUS
    assert source(SIDE,"ALL").parts[-2:]==(f"cycle{CYCLE}",SIDE)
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
    if METRIC:
        from metric_loss import PAIRS,Support,objective as metric_objective,select_rows
        import numpy as np
        from receiver import RECEIVERS
        ll=np.tile(np.repeat(np.arange(K[SIDE]),6),5)
        rr=np.repeat(RECEIVERS,6*K[SIDE])
        reject(lambda:select_rows(ll-1,rr,len(ll),2))
        eligible,rows=select_rows(ll,rr,len(ll),2)
        assert not (rr[rows]==RECEIVERS[2]).any()
        guide.support=Support(eligible,torch.randn(*rows.shape,64))
        reject(lambda:guide.support.examples(torch.tensor([2]),1))
        seen=set()
        for step in range(1,len(PAIRS)*(len(eligible)-1)+1):
            e,hold,g=guide.support.schedule(torch.tensor(eligible),step)
            assert len(g.unique())==5 and not (e==torch.arange(len(eligible))).any()
            seen.add((hold,int(e[0])))
        assert len(seen)==len(PAIRS)*(len(eligible)-1)
    for tx in (torch.tensor([-1,-1]),torch.tensor([1,-1]),torch.tensor([3,1])):
        opt.zero_grad(set_to_none=True)
        args=net,parts,x,tx,torch.tensor([0,2]),torch.tensor([1,-1]),guide
        if METRIC:
            loss,stats=metric_objective(*args,torch.tensor([0,1]),1)
            assert (stats[6]>0)==bool((tx==3).any()) and (stats[4]>0)==bool((tx==3).any())
            if (tx<0).all():
                assert stats[4:7].sum()==0
        else:
            loss,stats=objective(*args)
            assert (stats[5]>0)==bool((tx>=0).any())
        assert torch.isfinite(stats).all()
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
    reject(lambda:port.single(ARMS[1],inp[:1,:-1]))
    print("PASS",SIDE,CYCLE,FITS,ARMS,len(tasks))


if __name__=="__main__":
    test(*sys.argv[1:])
