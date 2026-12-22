import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).parent))
import pagr_ablate as a
import pagr_ablate_score as sc


def test_joint_restriction_refits_the_reduced_system():
    torch.manual_seed(701)
    x=torch.randn(360,304,dtype=torch.float64)
    y=torch.randn(360,dtype=torch.float64)
    for cols in a.COLUMNS.values():
        w=a.restrict(x.T@x,x.T@y,len(x),cols)
        active=[i+76*j for j in range(4) for i in cols]
        u=x[:,active]
        ref=torch.linalg.solve(u.T@u+.005*torch.diag((u*u).sum(0)),u.T@y)
        torch.testing.assert_close(w.flatten()[active],ref.float())
        assert not w[:,[k for k in range(76) if k not in cols]].any()


def test_wrong_seed_or_incomplete_views_rejected(tmp_path):
    n=5
    cfg=dict(run=a.RUN,side="lora",group="C0",truth_read=False,views=a.b.VIEWS,seeds=a.SEEDS,
             outputs=a.modes("C0"),reference=a.BASELINES["lora"].name)
    path=tmp_path/"complete.json"
    path.write_text(json.dumps(dict(cfg,seeds=a.SEEDS[::-1])))
    with pytest.raises(ValueError):
        sc.frozen(tmp_path,"lora","C0",{"rx":n})
    path.write_text(json.dumps(cfg))
    z={}
    for v in a.b.VIEWS:
        z["rx__"+v]=np.zeros((n,3,3),np.uint8)
        z["rx__"+v+"__shift"]=np.zeros((n,4),np.float32)
    np.savez(tmp_path/"predictions.npz",**z)
    assert sc.frozen(tmp_path,"lora","C0",{"rx":n})[0].shape==(7,n,3,3)
    z["rx__clean"][0,0,0]=10
    np.savez(tmp_path/"predictions.npz",**z)
    with pytest.raises(ValueError):
        sc.frozen(tmp_path,"lora","C0",{"rx":n})
    del z["rx__clean"]
    np.savez(tmp_path/"predictions.npz",**z)
    with pytest.raises(KeyError):
        sc.frozen(tmp_path,"lora","C0",{"rx":n})


def test_comparison_matrix_and_scored_outputs(tmp_path,monkeypatch):
    torch.set_num_threads(2)
    root=tmp_path/"wisig"
    root.mkdir()
    monkeypatch.setattr(sc,"ROOT",tmp_path)
    rng=np.random.default_rng(22)
    ref=rng.integers(0,6,(7,48,3,2),dtype=np.uint8)
    def checked(side,group):
        other=rng.integers(0,6,(7,48,3,len(a.modes(group))),dtype=np.uint8)
        strata={"split":np.repeat(["cross_rx","cross_both"],24),"rx":np.tile(["a","b"],24),
                "day":np.repeat(["0","1","2","3"],12)}
        return np.concatenate((ref,other),axis=-1),rng.normal(size=(7,48,4)),np.arange(48)%6,strata
    monkeypatch.setattr(sc,"checked_rows",checked)
    for group in a.GROUPS:
        d=root/group
        d.mkdir()
        a.b.save(d/"cost.json",dict(parameters=1,state_bytes=4,module_MACs=3,gpu="test",peak_MiB=1,
                                   g_ms=[1,2],gf_ms=[2,3]))
        sc.evaluate("wisig",group)
    sc.finish("wisig")
    rows=sc.read_csv(root/"summary.csv")
    assert len(rows)==31*8*2
    c=sc.read_csv(root/"contrasts.csv")
    assert len(c)==len(sc.contrasts())*8*2
    for row in c:
        vals={x["output"]:float(x["acc"]) for x in rows
              if x["view"]==row["view"] and x["population"]==row["population"]}
        assert float(row["delta_pp"])==pytest.approx(vals[row["left"]]-vals[row["right"]],abs=1.e-8)


def test_counterfactual_training_shapes():
    torch.set_num_threads(2)
    for key in a.C:
        model=a.student_model(key,256)
        a.validate("wisig",key,{**a.signature("wisig",key),**a.size(model)})
        assert sum(isinstance(x,a.LocalAndMLP) for x in model.core.layers)==2*(key=="C5")
        assert getattr(model.core,"refinement_steps",2)==(1 if key=="C4" else 2)


@pytest.mark.parametrize("key",a.C)
def test_changed_losses_and_gradients(key,monkeypatch):
    torch.set_num_threads(2)
    torch.manual_seed(7342)
    net=a.student_model(key,256)
    net.core.frame.fit(torch.randn(64,256,dtype=torch.complex64)/16,torch.ones(64))
    early,late=a.student.q.groups(net)
    x=torch.randn(52,256,dtype=torch.complex64)
    aux=torch.nn.Linear(64,128)
    data=dict(y=x,initial=.9*x,logit=torch.randn(52,2),final=.81*x,observation=.92*x,
              anchor=.88*x,tc=.93*x,features=torch.randn(52,16,128),
              teacher_feature=torch.randn(52,16),teacher_scores=torch.randn(52,8),
              clean_scores=torch.randn(52,8))
    calls=[]
    def reader(model,z,side):
        calls.append(len(z))
        return z.real[:,:8],z.imag[:,:16]
    monkeypatch.setattr(a.b,"forward",reader)
    loss,log=a.student.q.accumulate(net,"BLR22",aux,data,None,lambda z:z,"wisig",1.)
    assert calls==([] if key=="C1" else [26,26])
    assert torch.isfinite(log).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in [*early,*late,*aux.parameters()])
    if key in ("C1","C2"):
        assert log[7]==0 and log[9]==0
    assert bool(log[8]==0)==(key=="C3")
    assert bool(log[6]==0)==(key=="C1")
