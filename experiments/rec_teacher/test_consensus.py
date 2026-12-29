"""Focused source-only CPU tests for the deployed PGT2 and analytic operators."""
import sys
import torch
from types import SimpleNamespace

from common import N,RUN,SIDE
from consensus import (ARMS,PARENTS,SEED,Portfolio,check_state,coherent,contract,directions,
                       outputs,project,real_gain,rms)
from choice_jobs import matrix
from test_rec import reject


def test(folder,weights):
    torch.manual_seed(1)
    torch.set_num_threads(3)
    sys.path.insert(0,folder)
    import stable_echo
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    stable_echo.bind()
    n=N[SIDE]
    parent=EditBalance("PGT2",n).eval().requires_grad_(False)
    parent.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render)
    v=directions(n)
    other="wisig" if SIDE=="lora" else "lora"
    reject(lambda:directions(N[other]))
    state=dict(run=RUN,arm="CAG",side=SIDE,parent=str(PARENTS[SIDE]/"final.pt"),seed=SEED,vectors=v)
    check_state(state,"CAG")
    reject(lambda:check_state(dict(state,side=other),"CAG"))
    reject(lambda:check_state(dict(state,parent=str(PARENTS[other]/"final.pt")),"CAG"))
    reject(lambda:check_state(state,"OPR"))
    ops=Portfolio(api,parent,v)
    y=torch.randn(4,n,dtype=torch.complex64)
    z=parent(y)
    stack,_,_=ops(y)
    assert stack.shape==(len(y),10,n) and torch.isfinite(stack).all()
    torch.testing.assert_close(stack[:,0],z)
    assert (coherent(y)<=1).all()
    torch.testing.assert_close(project(z,z),torch.zeros_like(z),atol=1e-5,rtol=1e-5)
    delta=real_gain(z,y)
    ratio=torch.fft.fft(z+delta)/torch.fft.fft(z)
    assert ratio.imag.abs().max()<.002 and ratio.real.min()>.797 and ratio.real.max()<1.203
    torch.testing.assert_close(contract(y,torch.zeros_like(y[:,None].repeat(1,2,1))),y)
    for a,pick in outputs().items():
        k=int(pick(y,None)[0])
        batch=ops.single(a,y)
        torch.testing.assert_close(stack[:,k],batch)
        first=ops.single(a,y[:1])
        assert float(rms(first-batch[:1])/rms(batch[:1]))<.002
    jobs=list(matrix())
    assert len(jobs)==16 and not any(j[0] in ("cycle","fit","cache") for j in jobs)
    assert all(j[3]==[f"merge-{SIDE}-ALL"] for j in jobs if j[0]=="score")
    assert all(j[3]==[f"validate-{SIDE}-GATES"] for j in jobs if j[0]=="predict")
    print("PASS",SIDE,len(jobs),ARMS)


if __name__=="__main__":
    test(*sys.argv[1:])
