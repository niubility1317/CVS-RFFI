import numpy as np
import pytest
from experiments.osr import aligned_edge_coupling as runner,edge_coupling_verifier as m


def test_fractional_shift_and_common_phase_transform_and_exact_cubic_spectrum():
    g=np.random.default_rng(227)
    a=g.normal(size=(3,12))+1j*g.normal(size=(3,12))
    time=np.arange(80)
    x=a@np.exp(2j*np.pi*m.ACTIVE[:,None]*time/80.)
    fft=np.fft.fft(x*abs(x)**2,axis=1)/80.
    v,w=m.products(a)
    np.testing.assert_allclose(v,fft[:,m.EDGE],atol=1.e-10)
    rotation=lambda k:np.exp(1j*(.71-.31*k))
    p,q=m.products(a*rotation(m.ACTIVE))
    for before,after in ((v,p),(w,q)):
        np.testing.assert_allclose(after,before*rotation(m.EDGE),atol=1.e-10)


def test_repeated_energy_is_exactly_the_mean_off_diagonal_product():
    g=np.random.default_rng(32)
    z=g.normal(size=(8,8,20))+1j*g.normal(size=(8,8,20))
    target=sum((z[:,i]*z[:,j].conj()).real for i in range(8) for j in range(8) if i!=j)/56.
    np.testing.assert_allclose(m.edge_statistics(z)[2],target,atol=1.e-12)


def test_ideal_short_training_field_has_no_edge_energy_but_cubic_does():
    from experiments.osr.tangent import ideal
    p=ideal(np.arange(80)/4.,False)
    def measure(x):
        wave=np.resize(x[::4],256)
        return m.response(np.stack((wave.real,wave.imag))[None])[0]
    a,b=measure(p),measure(p+.03*p*abs(p)**2)
    assert np.max(a[30:36])<np.log(1.e-10)
    assert np.mean(b[30:36])>np.mean(a[30:36])+5.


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_spur_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
