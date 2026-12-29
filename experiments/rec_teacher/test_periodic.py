"""Real parent, synthetic paired records. Verify loss and deployment without query data."""
import sys
from types import SimpleNamespace
import numpy as np
import torch
from common import SIDE, N, RUN, CYCLE, BATCHES
from inherited import PARENTS
from periodic import Field, Portfolio, FITS, ARMS, SOURCE, objective, restore_field, stages, rms
from train import pair_info
from choice_jobs import matrix
from test_rec import reject


def test(folder,weights):
    torch.set_num_threads(3)
    torch.manual_seed(7)
    sys.path.insert(0,folder)
    from pagr_edit_balance import EditBalance,render
    from btl1_adaptive import packet
    import stable_echo
    stable_echo.bind()
    n=N[SIDE]
    old=EditBalance("PGT2",n).eval().requires_grad_(False)
    old.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render)
    clean=torch.randn(2,n,dtype=torch.complex64)
    inp=clean.repeat_interleave(4,0)+.07*torch.randn(8,n,dtype=torch.complex64)
    parts=stages(api,old,inp)
    torch.testing.assert_close(parts[-1],old(inp))
    teacher=lambda z:(z.real[:,:6],z.real[:,:50])
    ids=np.arange(40)
    arr=np.stack((ids,ids+40,ids),1)
    extra=np.zeros(40,dtype=np.int64)
    t=dict(extra=extra,parent=extra,channel=arr,session=arr,noise=arr+np.array([0,0,120]))
    pair_info(t)
    reject(lambda:pair_info(dict(t,noise=arr)))
    reject(lambda:pair_info(dict(t,session=t["noise"])))
    reject(lambda:pair_info(dict(t,parent=extra-1)))
    fields={}
    for a in FITS:
        field=Field(a)
        assert not field(parts).any()
        opt=torch.optim.AdamW(field.parameters())
        for _ in range(2):
            opt.zero_grad()
            loss,v=objective(field,parts,clean,torch.tensor([0,2]),torch.tensor([1,-1]),teacher,1.)
            assert torch.isfinite(v).all() and v[2]>0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(field.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        out=field(parts)
        assert out.abs().max()>0 and (rms(out)/rms(parts[-1])).max()<.12001
        state=dict(field=field.state_dict(),key=a,run=RUN,side=SIDE,cycle=CYCLE,
                   parent=str(PARENTS[SIDE]/"final.pt"),step=6*BATCHES[SIDE])
        fields[a]=restore_field(state,a,"cpu")
        reject(lambda:restore_field(dict(state,side="wrong"),a,"cpu"))
        reject(lambda:restore_field(dict(state,step=1),a,"cpu"))
        for arm in ARMS:
            if SOURCE[arm]==a:
                torch.testing.assert_close(restore_field(state,arm,"cpu")(parts),out)
    port=Portfolio(api,old,fields)
    with torch.no_grad():
        z=port(inp[:2])[0]
        for j,a in enumerate(ARMS,4):
            calls=[]
            hooks=[f.register_forward_hook(lambda m,args,result:calls.append(m.key)) for f in fields.values()]
            port.single(a,inp[:1])
            for hook in hooks:
                hook.remove()
            assert calls==[SOURCE[a]]
            single=Portfolio(api,old,{SOURCE[a]:fields[SOURCE[a]]}).single(a,inp[:1])
            assert float(rms(single-z[:1,j])/rms(single))<.002
    jobs=list(matrix())
    assert len(jobs)==20 and [j[2] for j in jobs if j[0]=="fit"]==list(FITS)
    assert all(j[3]==[f"merge-{SIDE}-ALL"] for j in jobs if j[0]=="score")
    print("PASS",SIDE,len(jobs),sum(p.numel() for p in fields["PEER"].parameters()))


if __name__=="__main__":
    test(*sys.argv[1:])
