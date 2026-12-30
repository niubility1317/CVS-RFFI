"""Paired action masks, projection and source-only routing on one side only."""
import sys
from types import SimpleNamespace
import torch
from common import PHYSICAL, CYCLE, PREVIOUS, FIELD_RUN, SIDE, N, K, source
from anchor import relations
from choice_fit import optimize, optimizer
from choice_eval import shared_batch
from choice_jobs import matrix
from physics_bank import ARMS, allowed, repeat_delta
from stacked import A, ACTIONS, D, Gate, Portfolio, fold_edits, targets, choose_transfer
from inherited import rms
from test_rec import reject


def test(folder,weight):
    torch.set_num_threads(2)
    torch.manual_seed(811)
    assert PHYSICAL and CYCLE==12 and ("anchor-"+SIDE) in PREVIOUS and ("rxout-"+SIDE) in FIELD_RUN
    assert source(SIDE,"ALL").parts[-2:]==("cycle12",SIDE)
    assert A==9==len(ACTIONS)
    n=N[SIDE]
    reject(lambda:source("lora" if SIDE=="wisig" else "wisig","ALL"))
    reject(lambda:allowed("invalid"))
    p=20 if n==256 else 1024
    repeat=torch.randn(4,p,dtype=torch.complex64).repeat(1,n//p+1)[:,:n]
    assert repeat_delta(repeat).abs().max()<1e-5
    assert torch.isfinite(repeat_delta(torch.zeros_like(repeat))).all()
    sys.path.insert(0,folder)
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    import stable_echo
    stable_echo.bind()
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"),strict=True)
    def reader(z):
        return z.real[:,:K[SIDE]],z.real[:,:24]
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render,decide=lambda m,y,t:reader(y)[0].argmax(-1))
    fields={a:(lambda parts,j=i:torch.ones_like(parts[0])*(j+1)*.002) for i,a in enumerate(["XA","XB","XC","XD","XE"])}
    port=Portfolio.__new__(Portfolio)
    port.api,port.base,port.update,port.guide,port.folds=api,base,fields["XA"],reader,fields
    tx=torch.tensor([1,0,-1,1,0,-1])
    rx=torch.tensor([0,0,0,1,1,2])
    y=torch.randn(24,n,dtype=torch.complex64)
    parts,q=port.parts(y)
    delta=fold_edits(fields,parts,rx.repeat_interleave(4),6)
    z,x,p,h=port.features(parts,q,delta,return_embedding=True)
    assert z.shape==(24,9,n) and x.shape==(24,9,D) and torch.isfinite(z).all()
    torch.testing.assert_close(z[:,0],base(y))
    torch.testing.assert_close(z[:1],port(y[:1])[0],atol=1.e-4,rtol=1.e-4)
    ratio=rms(z[:,5]-z[:,0])/rms(z[:,0])
    assert ratio.max()<=.075001
    a,b=torch.fft.fft(z[:,0],norm="ortho"),torch.fft.fft(z[:,6],norm="ortho")
    assert (a.conj()*b).imag.norm()<1.e-5*a.norm()*b.norm()
    labels,w,group=targets(p,tx,rx)
    aux=torch.cat((labels[:,:,:1],relations(h,tx,rx)),dim=2)
    gates={k:Gate(k) for k in ARMS}
    assert torch.isfinite(optimize(gates,optimizer(gates),(x,aux,w,group))).all()
    for key,g in gates.items():
        a=g(x,p)
        assert set(a.tolist())<=set(allowed(key)) and torch.equal(a[:1],g(x[:1],p[:1]))
        if key in ("BASE5","DURA","CYCLE"):
            v=x.clone()
            denied=[k for k in range(A) if k not in allowed(key)]
            v[:,denied]=100.
            assert torch.equal(g(v,p),a)
            torch.testing.assert_close(g.loss(x,aux,w,group),g.loss(v,aux,w,group))
    baseline={a:dict(six=.01,clean=0.,worst_rx=0.,open=0.,proxy_auc=.01,proxy_oscr=.01) for a in ARMS}
    assert choose_transfer(baseline,{k:dict(x,proxy_oscr=-.001) for k,x in baseline.items()})=="PARENT"
    yhat,_=shared_batch(api,[(i,None,lambda x:x) for i in range(3)],port,gates,y[:4])
    tasks=list(matrix())
    assert len(tasks)==23 and yhat.shape==(4,7,3)
    assert all(t[3]==["merge-"+SIDE+"-ALL"] for t in tasks if t[0]=="score")
    print("PASS",SIDE,CYCLE,A,ARMS,len(tasks))


if __name__=="__main__":
    test(*sys.argv[1:])
