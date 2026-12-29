import numpy as np
import pytest
from experiments.osr import aligned_old_space as runner,old_space_verifier as m


def test_unit_probe_readout_with_project_tensor_bridge(monkeypatch):
    import torch
    from types import SimpleNamespace
    weights=torch.eye(160)[:,:6]
    reader=SimpleNamespace(classify_features=lambda x:x@weights)
    data=np.zeros((2,*m.old.INPUT))
    data[:,0]=1.
    data[:,-48::6]=1.
    monkeypatch.setattr(m.old,"encode",lambda *args:data)
    a=m.encode(reader,np.zeros((2,2,256)),"cpu",2)
    np.testing.assert_allclose(a[:,-1],0.)
    np.testing.assert_allclose(a[:,-161],5./6.)


def test_component_preserves_centered_readout_and_null_part_has_no_contrast():
    rng=np.random.default_rng(209)
    W=rng.normal(size=(160,6))
    x=rng.normal(size=(40,160))
    p=m.project(x,W)
    delta=(x-p)@W
    np.testing.assert_allclose(delta-delta.mean(1,keepdims=True),0.,atol=1.e-10)
    np.testing.assert_allclose(m.project(x,W[:,::-1]+rng.normal(size=(160,1))),p,atol=1.e-10)
    np.testing.assert_allclose((p*(x-p)).sum(1),0.,atol=1.e-10)


def test_soft_penalty_only_for_original_names_and_negative_ranks():
    rng=np.random.default_rng(9)
    x=rng.normal(size=(4,26,len(m.METHODS)))
    out=m.decision(np.zeros((4,26)),x,np.arange(26)<6)
    assert (out[:,6:]==out[:,6:,1:2]).all()
    assert (out[:,:,0]<=out[:,:,1]).all()
    assert np.all(out[:,:,0][x[:,:,0]>=0]==out[:,:,1][x[:,:,0]>=0])


def test_original_classifier_controls_equal_parent():
    rng=np.random.default_rng(209)
    q=rng.normal(size=(33,*m.INPUT))
    x,e=m.measure(q)
    model,_=m.calibrate(x[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1))
    z=m.scores(model,x[30:],e[30:])
    previous=m.old.scores(model[:2],x[30:,:m.old.WIDTH],e[30:,:1])
    margin=rng.normal(size=(3,6))
    left=m.decision(margin,z,True)
    right=m.old.decision(margin,previous,True)
    np.testing.assert_allclose(left[:,:,[11,15,1]],right[:,:,[11,0,1]],atol=1.e-10)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(186)
    iq=rng.normal(size=(57,*m.INPUT))
    ids=tuple(range(55))
    names=tuple("abcdefghijk")
    b=m.Bank()
    b.register(iq[:30],names[:6],ids[:30],space="s")
    first=tmp_path/"six.npz"
    b.save(first)
    with pytest.raises(ValueError):
        b.register(iq[30:55],names[6:],ids[:25],space="s")
    assert len(b.names)==6
    b.register(iq[30:55],names[6:],ids[30:],space="s")
    two=tmp_path/"eleven.npz"
    b.save(two)
    with pytest.raises(ValueError):
        m.Bank.load(first,names,ids,space="s")
    with pytest.raises(ValueError):
        m.Bank.load(two,names,ids,space="q")
    with pytest.raises(ValueError):
        m.Bank.load(two,names[::-1],ids,space="s")
    loaded=m.Bank.load(two,names,ids,space="s")
    raw=m.scores(b.model,*m.measure(iq[-2:]))
    np.testing.assert_allclose(raw,m.scores(loaded.model,*m.measure(iq[-2:])),atol=1.e-10)
    base=rng.normal(size=(2,11,len(runner.CONTROL)))
    matrix=runner.fuse(base,raw)
    for j in (0,10):
        for k in m.METHODS:
            u=loaded.verify(iq[-1],names[j],base[-1,j,runner.CONTROL.index("locked_clipped")],space="s",method=k)
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_oldspace_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
