"""Run once per side with the local deployment code and corresponding aligned weight."""
import sys
import copy
from pathlib import Path
import torch
from common import SIDE, N, K, ARMS, source
from continue_pagr import objective
from inherited import Refinement, PacketAction
from dispatch import jobs


def test(model_dir, weights):
    torch.manual_seed(2026122817)
    torch.set_num_threads(3)
    n=N[SIDE]
    sys.path.insert(0,str(model_dir))
    from pagr_edit_balance import EditBalance, render
    from btl1_adaptive import packet
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"),strict=True)
    y=torch.randn(8,n,dtype=torch.complex64)
    reference=base(y)
    import stable_echo
    stable_echo.bind()
    from unittest.mock import patch
    lu=torch.linalg.solve
    def reject_lu(a,b,*args,**kwargs):
        if a.shape[-2:]==(17,17):
            raise RuntimeError("unexpected batched LU in PAGR echo")
        return lu(a,b,*args,**kwargs)
    with patch("torch.linalg.solve",reject_lu):
        stable=base(y)
    error=(stable-reference).norm()/reference.norm()
    print("relative IQ difference",float(error))
    assert torch.isfinite(error) and error<1e-4
    reference=stable
    action=PacketAction(y,reference)
    x,v=y[:4],y[4:]
    op=PacketAction(x,v)
    torch.testing.assert_close((op(x).conj()*v).real.sum(1),(x.conj()*op.adjoint(v)).real.sum(1),
                               rtol=2e-4,atol=2e-4)
    try:
        source("lora" if SIDE=="wisig" else "wisig","ALL")
    except ValueError:
        pass
    else:
        raise AssertionError("wrong side accepted")
    assert len(list(jobs()))==20
    def probe(z):
        return z.real[:,:K[SIDE]],torch.view_as_real(z[:,:64]).flatten(1)
    for arm in ARMS:
        model=Refinement(SIDE,arm,copy.deepcopy(base),packet,render).eval()
        with torch.no_grad():
            z=model(y)
            torch.testing.assert_close(z,reference,atol=2e-6,rtol=1e-5)
            torch.testing.assert_close(model(y[:1])[0],z[0],atol=1e-4,rtol=1e-4)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001)
        for labels in (torch.tensor([-1,-1]),torch.tensor([1,0])):
            opt.zero_grad()
            loss,_=objective(model,base,probe,y[:6].reshape(2,3,-1),y[6:],labels)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            assert norm>0
            opt.step()
        print(SIDE,arm,'start_error',float((z-reference).abs().max()),'trainable',
              sum(p.numel() for p in model.parameters() if p.requires_grad))


if __name__=="__main__":
    test(Path(sys.argv[1]),Path(sys.argv[2]))
