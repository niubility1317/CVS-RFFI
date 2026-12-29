import numpy as np
import pytest
from experiments.osr import aligned_tangent_identity as runner,tangent_identity_verifier as m


def test_axial_shift_vanishes_only_on_the_tangent_plane():
    g=np.random.default_rng(18)
    q=g.normal(size=(9,31))
    p=m.unit(g.normal(size=31))
    a=m.tangent(q,p)
    np.testing.assert_allclose(a,m.tangent(q+g.normal(size=(9,1))*p,p),atol=1.e-11)
    np.testing.assert_allclose(a@p,0.,atol=1.e-12)


def test_dual_factor_matches_primal_inverse_square_root():
    g=np.random.default_rng(2)
    v=m.unit(g.normal(size=(6,4,32)))
    x=m.unit(g.normal(size=(12,32)))
    r=(v-v.mean(1,keepdims=True)).reshape(-1,32)
    W=r.T@r
    scale=(W*W).sum()/np.trace(W)
    a,U=np.linalg.eigh(np.eye(32)+W/scale)
    v1=m.transform(x,m.factor(v))
    v2=m.unit(((x@U)/np.sqrt(a))@U.T)
    np.testing.assert_allclose(v1,v2,atol=1.e-11)


def test_full_direction_control_preserved():
    g=np.random.default_rng(84)
    v=g.normal(size=(6,1,m.WIDTH))+g.normal(size=(6,4,m.WIDTH))
    x=g.normal(size=(9,m.WIDTH))
    a=m.sphere.readout(m.sphere.fit(v),x)[0]
    b=m.readout(m.fit(v),x)[0]
    np.testing.assert_allclose(a[:,0],b[:,1],atol=1.e-11)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_tangent_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
