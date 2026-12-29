import numpy as np
import pytest
from experiments.osr import aligned_orbit_radius as runner,orbit_radius_verifier as m


def test_radius_invariant_to_cyclic_phase_shift_and_separates_constant_gain():
    g=np.random.default_rng(14)
    v=[{k:g.normal(size=(3,9)) for k in ("z_id","t_emb","f_emb","pa_local","sig_views")} for _ in range(8)]
    a=m.amplitudes(v)
    b=m.amplitudes(v[3:]+v[:3])
    np.testing.assert_allclose(a,b,atol=1.e-12)
    c=m.amplitudes([{k:2.*u for k,u in f.items()} for f in v])
    np.testing.assert_allclose(c[:,:7],a[:,:7]+np.log(2.),atol=1.e-12)
    np.testing.assert_allclose(c[:,7:],a[:,7:],atol=1.e-12)
    with pytest.raises(ValueError):
        m.amplitudes(v[:-1])


def test_no_between_device_variation_has_neutral_log_odds():
    g=np.random.default_rng(4)
    v=np.broadcast_to(g.normal(size=(1,5,m.SIZE)),(6,5,m.SIZE))
    a,b=m.likelihood(m.fit(v),g.normal(size=(9,m.SIZE)))
    np.testing.assert_allclose(a,0.,atol=1.e-10)
    np.testing.assert_allclose(b,0.,atol=1.e-10)


def test_early_adjustment_does_not_touch_newly_enrolled_names():
    g=np.random.default_rng(99)
    x,e=m.measure(g.normal(size=(58,*m.INPUT)))
    base=m.calibrate(x[:55].reshape(11,5,-1),e[:55].reshape(11,5,-1))[0]
    s=m.scores(base,x[-3:],e[-3:])
    np.testing.assert_array_equal(s[:,6:,0],s[:,6:,1])
    np.testing.assert_array_equal(s[:,:,m.METHODS.index("first_stage")],s[:,:,1])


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_radius_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
