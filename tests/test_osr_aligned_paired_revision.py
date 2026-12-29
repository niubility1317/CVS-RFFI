import numpy as np
import pytest
from experiments.osr import aligned_paired_revision as runner,paired_revision_verifier as m


def test_common_support_drift_cancels_and_releases_increase():
    g=np.array([[-1.,2.],[1.,1.]])
    gp=g[:,None,:]+np.arange(5)[None,:,None]
    z=m.revision(g,g*0,gp,gp*0)
    np.testing.assert_allclose(z[:,0],g[-1])
    assert z[0,m.METHODS.index("independent")]<z[0,0]
    gp[-1]=gp[-1,::-1].copy()
    other=m.revision(g,g*0,gp,gp*0)
    np.testing.assert_allclose(other[:,0],g.min(0))


def test_history_lower_and_upper_for_every_suffix():
    r=np.random.default_rng(38)
    for t in range(1,5):
        g,l=r.normal(size=(2,t,70))
        gp,lp=r.normal(size=(2,t,5,70))
        out=m.revision(g,l,gp,lp)
        for name in ("stable","uncertain","independent","unanimous","weakest","median",
                     "guard_variance","conditional_variance","direct"):
            a=out[:,m.METHODS.index(name)]
            assert np.all(a+1.e-12>=out[:,1]) and np.all(a<=out[:,2]+1.e-12)
        np.testing.assert_allclose(out[:,-3],out[:,-1]+out[:,-2],atol=1.e-12)


def test_agrees_with_existing_joint_history_without_release():
    from experiments.osr import joint_history_verifier as ref
    r=np.random.default_rng(61)
    x,e=m.measure(r.normal(size=(57,*m.INPUT)))
    bank=m.calibrate(x[:55].reshape(11,5,-1),e[:55].reshape(11,5,-1))[0]
    here=m.scores(bank,x[-2:],e[-2:])
    before=ref.scores(bank,x[-2:],e[-2:])
    for field in ("paired","now","guarded","split"):
        np.testing.assert_allclose(here[:,:,m.METHODS.index(field)],before[:,:,ref.METHODS.index(field)],atol=1.e-10)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_revision_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
