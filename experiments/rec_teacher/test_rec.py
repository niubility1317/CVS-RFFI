import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from common import ARMS, K, N, VIEWS, validate_bank
from dispatch import choices, jobs
from objective import Training
from rec_model import Teacher, load_teacher
from train import checked
from validation import episodes
from evaluation import fixed


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("accepted invalid input")


def exercise(side, path):
    n = N[side]
    y = np.random.default_rng(9).normal(size=(120,n)).astype(np.complex64)
    y += 1j*y[:,::-1].copy()
    p = np.random.default_rng(4).permutation(120)
    tx = np.full(40,-1)
    tx[:4] = [0,0,1,1]
    rx = np.tile([1,3],20)
    t = dict(ids=np.r_[0:4,8000:8036],tx=tx,rx_i=rx,clean=y.reshape(10,4,3,n)[:,:,1],
             permutation=p,physics=np.ones((10,4,3,7),np.float32))
    reject(lambda: checked(side,y,dict(t,tx=np.zeros(40))))
    reject(lambda: checked(side,y,dict(t,permutation=np.zeros(120))))
    batch = checked(side,y[p],t)
    torch.testing.assert_close(batch[0][batch[2]],torch.from_numpy(y))
    def guide(x):
        a = x.real[:,:K[side]]
        return a,a
    for arm in ARMS:
        model = Training(side,arm,h=32,depth=2)
        loss,_ = model(batch,guide)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        assert (model.tx_head.out.weight.grad is not None) == ("T" in arm)
        assert (model.rx_head.out.weight.grad is not None) == ("R" in arm)
        assert model.teacher.filter.weight.grad.abs().sum()>0
    net = Teacher(side).eval()
    print(side,sum(p.numel() for p in net.parameters()))
    x = batch[0][:3]
    with torch.no_grad():
        z = net(x)
        torch.testing.assert_close(z[0],net(x[:1])[0],atol=1e-5,rtol=1e-4)
        reject(lambda:net(x[:,1:]))
        torch.save(dict(side=side,teacher=net.state_dict()),path/"teacher.pt")
        torch.testing.assert_close(load_teacher(path/"teacher.pt")(x),z)
    cfg=dict(side=side,cycle=0,seed=2026122809,additional_shift=24)
    for key in ("config","complete"):
        (path/(key+".json")).write_text(json.dumps(cfg))
    reject(lambda:validate_bank(side,"B",path))
    reject(lambda:fixed_bad(path,side))
    h=torch.randn(60,8)
    episodes(h,np.repeat(np.arange(6),10),np.tile([0,1],30))


def fixed_bad(path,side):
    from common import RUN,SEEDS
    (path/"predicted.json").write_text(json.dumps(dict(run=RUN,side=side,arm="B",seeds=SEEDS,truth_read=True)))
    fixed(path,side,"B",{"main":1},VIEWS)


if __name__=="__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.pagr_teacher_precompute import batches
    assert "leo_practical.channel" not in sys.modules, "preload shadows registered simulator"
    torch.set_num_threads(3)
    for side in N:
        with tempfile.TemporaryDirectory() as tmp:
            exercise(side,Path(tmp))
    cards={i:(str(i),17000) for i in range(8)}
    assert choices(cards,{},{"OSR":{"ready":[{"peak_mib":13000}]}},12000)==[4,5,6,7,2,3,1]
    assert 4 not in choices(cards,{("4",91):2000},{"REC":{"reservations":[dict(gpu=4,pid=91,peak_mib=9000)]}},9000)
    rows=list(jobs())
    assert len(rows)==len(set(j[:3] for j in rows))==87
    print("PASS",len(rows))
