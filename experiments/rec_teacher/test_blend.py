"""Check physically bounded zero-start mixing and the legal source role mapping on CPU."""
import sys
from types import SimpleNamespace
import torch

from blend import ACTIONS, ARMS, Mixer, Portfolio, check_mixer, inputs, outputs
from blend_fit import grouped, loss_fn, pair_geometry
from common import BATCHES, CYCLE, FIELD_RUN, K, N, PREVIOUS, RUN, SIDE, source
from inherited import PARENTS, rms
from choice_eval import shared_batch
from choice_jobs import matrix
from test_rec import reject


def check_reader_order():
    # The archived guidance loader takes over the experiments namespace.
    # Exercise that conflict without loading any IQ, old package or CUDA context.
    from pathlib import Path
    from types import ModuleType
    from unittest.mock import patch
    import blend_fit
    class Loaded(Exception):
        pass
    def old_reader(*args):
        package=ModuleType("experiments")
        package.__path__=[]
        sys.modules["experiments"]=package
        return None,None
    def retrieve(*args):
        from experiments.pagr_teacher_precompute import batches
        assert callable(batches)
        raise Loaded()
    with patch.dict(sys.modules),patch.object(sys,"path",[str(Path(__file__).resolve().parents[2]),*sys.path]), \
         patch.multiple(blend_fit,reader_api=lambda side:None,new_model=lambda arm:(None,None),
                        Portfolio=lambda *a,**k:None,guidance=old_reader,batches=retrieve):
        sys.modules.pop("experiments.pagr_teacher_precompute",None)
        sys.modules.pop("experiments",None)
        try:
            blend_fit.smoke()
        except Loaded:
            return
        raise AssertionError("source reader was bypassed")


def exercise(folder,weight):
    check_reader_order()
    torch.set_num_threads(2)
    torch.manual_seed(931)
    assert CYCLE==13 and "physics-"+SIDE in PREVIOUS and "rxout-"+SIDE in FIELD_RUN
    assert source(SIDE,"ALL").parts[-2:]==("cycle13",SIDE)
    reject(lambda:source("lora" if SIDE=="wisig" else "wisig","ALL"))
    cases=list(matrix())
    assert len(cases)==23 and {t[2] for t in cases if t[0]=="fit"}==set(ARMS)
    assert all(len(t[3])==6 for t in cases if t[0]=="validate")
    assert all(t[3]==["merge-"+SIDE+"-ALL"] for t in cases if t[0]=="score")
    ix=torch.tensor([1,14,18,35])
    tx=torch.full((40,),-1)
    tx[ix]=torch.tensor([0,0,1,1])
    rx=torch.arange(40)%5
    rx[ix]=torch.tensor([0,1,0,1])
    perm=torch.randperm(120)
    clean=torch.arange(40).reshape(-1,1)
    noisy=torch.arange(120).view(-1,1)
    pack,groups,t,r=grouped([noisy[perm],clean,perm.argsort(),tx,rx])
    assert torch.equal(pack[:,1:,0],pack[:,0]*3+torch.arange(3))
    assert torch.equal(pack[:4,0,0],ix) and torch.equal(groups[:4],r)
    reject(lambda:grouped([noisy,clean,perm,tx.clamp_min(0),rx]))
    reject(lambda:pair_geometry(torch.eye(4),torch.eye(4)[:,None],t,torch.zeros_like(r)))
    reject(lambda:pair_geometry(torch.eye(4),torch.eye(4)[:,None],t-1,r))
    teacher=torch.eye(2)[t]
    assert pair_geometry(teacher,teacher[:,None],t,r)==0
    assert pair_geometry(teacher,teacher.flip(0)[:,None],t,r)>0
    row=dict(run=RUN,side=SIDE,arm=ARMS[0],cycle=CYCLE,field_run=FIELD_RUN,
             parent=str(PARENTS[SIDE]/"final.pt"),step=6*BATCHES[SIDE],actions=ACTIONS)
    cfg=dict(step=row["step"],source=dict(row,u_tx_reads=0,query_reads=0),query_reads=0)
    check_mixer(ARMS[0],row,cfg)
    for bad in (dict(side="other"),dict(step=0),dict(field_run=PREVIOUS),dict(parent="wrong")):
        reject(lambda:check_mixer(ARMS[0],dict(row,**bad),cfg))
    reject(lambda:check_mixer(ARMS[0],row,dict(cfg,source=dict(cfg["source"],u_tx_reads=1))))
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
    port=Portfolio.__new__(Portfolio)
    port.api,port.base,port.update=api,base,lambda parts:.015*(parts[2]-parts[-1])
    port.nets={a:Mixer(a) for a in ARMS}
    y=torch.randn(16,n,dtype=torch.complex64)
    parts,_=port.parts(y)
    data=inputs(parts,port.update(parts))
    for key,net in port.nets.items():
        assert torch.equal(net(data),data[0])
        opt=torch.optim.AdamW(net.parameters(),lr=.0004)
        loss,_=loss_fn(key,data[0],net(data),y[::4],reader,(t,r),.5)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(net.readout.weight.grad).all()
        assert net.readout.weight.grad.abs().max()>0
        opt.step()
        out=net(data)
        assert (rms(out-data[0])/rms(data[0])).max()<.08501
        torch.testing.assert_close(port.single(key,y[:1]),out[:1],atol=.00015,rtol=.00015)
        if key=="REAL":
            v=torch.fft.fft(data[0]).conj()*torch.fft.fft(out)
            assert v.imag.norm()<1e-5*v.real.norm()
    got,idx=shared_batch(api,[(i,None,lambda x:x) for i in range(3)],port,outputs(),y[:2])
    assert got.shape==(2,7,3) and idx[0].tolist()==[0,5,6,7,8,9,10]
    reject(lambda:port.single(ARMS[0],y[:1,:-1]))
    print("PASS",SIDE,CYCLE,len(cases),ARMS)


if __name__=="__main__":
    exercise(*sys.argv[1:])
