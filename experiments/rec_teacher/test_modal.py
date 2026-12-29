"""Single-side regression and protocol negatives. No real evaluation waveforms."""
import sys
from types import SimpleNamespace
import numpy as np
import torch
from common import CARRIER,CYCLE,SIDE,K,N,source
from modal import ARMS,DIM,Frame,Teacher,rectangle,outputs
from modal_fit import extract,optimize
from inherited import rms
from train import checked
from choice_jobs import matrix
from test_rec import reject


def test(folder,weight):
    sys.path.insert(0,folder)
    torch.manual_seed(18)
    torch.set_num_threads(3)
    from pagr_edit_balance import EditBalance,render
    from btl1_adaptive import packet
    import stable_echo
    stable_echo.bind()
    assert CYCLE==(6 if CARRIER else 5) and f"cycle{CYCLE}" in str(source(SIDE,"ALL"))
    reject(lambda:source("lora" if SIDE=="wisig" else "wisig","ALL"))
    jobs=list(matrix())
    assert len(jobs)==29 and {j[2] for j in jobs if j[0]=="fit"}==set(ARMS)
    assert all(j[3]==[f"validate-{SIDE}-GATES"] for j in jobs if j[0]=="predict")
    assert all(j[3]==[f"merge-{SIDE}-ALL"] for j in jobs if j[0]=="score")
    n=N[SIDE]
    y=np.zeros((120,n),np.complex64)
    ids=np.r_[8000:8036,0:4]
    tx=np.full(40,-1)
    tx[-4:]=[1,2,2,1]
    rx=np.tile([1,1,3,3],10)
    t=dict(ids=ids,tx=tx,rx_i=rx,clean=y[::3].reshape(10,4,n),permutation=np.arange(120),
           physics=np.ones((40,3,7),np.float32))
    row=checked(SIDE,y,t)
    reject(lambda:checked(SIDE,y,dict(t,tx=tx.clip(0))))
    shift=[*range(4,39),0,1,2,3,39]
    reject(lambda:checked(SIDE,y,dict(t,tx=tx[shift],rx_i=rx[shift],ids=ids[shift])))
    labels,radios=row[3:5]
    t1,t2=rectangle(labels.float()[:,None],labels,radios)
    assert (float(t1),float(t2))==(1.,0.)
    r1,r2=rectangle((radios==radios[-1]).float()[:,None],labels,radios)
    assert (float(r1),float(r2))==(0.,1.)
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render)
    port=Frame(api,base)
    def guide(z):
        return z.real[:,:K[SIDE]],torch.view_as_real(z[:,:32]).flatten(1)
    z=torch.randn(8,n,dtype=torch.complex64)
    clean=z+.1*torch.randn_like(z)
    x,ctx=port.encode(z)
    assert x.shape==(8,DIM)
    torch.testing.assert_close(base(z),ctx[0])
    one=port.encode(z[:1])[0]
    torch.testing.assert_close(x[:1],one,atol=.003,rtol=.003)
    f,ref,w=extract((port,guide),z,clean)
    assert w[:,:128].mean()>0 and torch.isfinite(w).all() and torch.isfinite(ref).all()
    goal=port.target(ctx,clean*(.1+.3j))
    torch.testing.assert_close(ref[:,:128],goal,rtol=.001,atol=.001)
    if CARRIER:
        from carrier import gain_only,reference_rotation,regularizer
        turns=torch.tensor([-.82,-.25,.15,1.3,.4,.7,-1.23,0.])
        t=torch.arange(n)[None]/n
        a=torch.exp(2j*torch.pi*turns[:,None]*t)
        z0=torch.ones_like(a)
        aligned=a*reference_rotation(z0,a).conj()
        assert float((aligned-aligned[:,:1]).abs().mean())<.001
        delta=gain_only(torch.randn(8,128),x).reshape(8,64,2)
        raw=x[:,:128].reshape_as(delta)
        assert (raw[:,:,0]*delta[:,:,1]-raw[:,:,1]*delta[:,:,0]).abs().max()<1.e-5
        assert (delta.norm(dim=-1)<=raw.norm(dim=-1)*.25+1.e-6).all()
        code=torch.zeros(40,3,64)
        assert regularizer("SPREAD",code,delta,None)>0
        assert regularizer("GUARD",code,x,-x)==0 and regularizer("GUARD",code,x,x)>0
        assert ref.shape==w.shape==(8,256)
    limit=port.render(ctx,torch.randn_like(ref[:,:128])*10)
    assert (rms(limit-ctx[0])<=.04001*ctx[2]).all()
    for arm,select in outputs().items():
        model=Teacher(arm,64)
        assert int(select(x,None)[0])==list(ARMS).index(arm)+4
        assert torch.equal(port.render(ctx,model(x)),ctx[0])
        data=[i.repeat(20,1) for i in (f,ref,w)]+[labels,radios,torch.randn(40,3,3)]
        loss=optimize(model,torch.optim.AdamW(model.parameters()),data)
        assert torch.isfinite(loss).all() and model(x).abs().max()>0
        assert (loss[4]==0)==(arm in ("IQ","SENSE"))
    print("PASS",SIDE,DIM,len(jobs),sum(p.numel() for p in Teacher(ARMS[0]).parameters()))


if __name__=="__main__":
    test(*sys.argv[1:])
