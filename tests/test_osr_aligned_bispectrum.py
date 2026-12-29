import numpy as np
import pytest
import torch
from experiments.osr import bispectrum_verifier as m,aligned_bispectrum as runner


def transformed(x):
    return m.reduce_views(x.flatten(2)).reshape(len(x[0]),*m.INPUT)


def test_cyclic_phase_shift_and_unmatched_harmonic():
    g=torch.Generator().manual_seed(190)
    x=torch.randn(8,2,m.CHANNELS,64,generator=g)
    a=transformed(x)
    keep=[i for i,k in enumerate(m.GROUPS) if k!="mismatch"]
    for i in (1,2,4,7):
        b=transformed(x.roll(i,0))
        torch.testing.assert_close(a[:,keep],b[:,keep],atol=2.e-5,rtol=1.e-5)
        assert torch.linalg.norm(a[:,7]-b[:,7])>1.
    torch.testing.assert_close(a[:1],transformed(x[:,:1]),rtol=1.e-5,atol=1.e-5)


def test_bispectrum_recovers_known_harmonic_phase_and_locality():
    angle=torch.arange(8)[:,None,None,None]*2*torch.pi/8
    phase=torch.randn(1,1,m.CHANNELS,64,generator=torch.Generator().manual_seed(12))
    x=torch.cos(angle+phase)+torch.cos(2.*(angle+phase)+.7)
    y=transformed(x)
    b=torch.view_as_complex(y[:,4].contiguous())
    np.testing.assert_allclose(b.numpy(),np.exp(-.7j),atol=1.e-5)
    assert torch.linalg.norm(y[:,6])<.4*torch.linalg.norm(y[:,4])
    assert torch.isfinite(transformed(torch.zeros_like(x))).all()


def test_measured_grid_only_and_radial_degeneracy():
    with pytest.raises(ValueError):
        m.measure(np.ones((3,2,256)))
    rng=np.random.default_rng(190)
    z=rng.normal(size=(1,5,9,8))
    h=m.radial_fit(np.tile(z,(6,1,1,1)))
    np.testing.assert_allclose(m.radial_score(h,z[0]),0.,atol=1.e-12)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(190)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_c8_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
