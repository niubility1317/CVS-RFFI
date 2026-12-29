import numpy as np
import pytest
from experiments.osr import aligned_impostor_precision as runner,impostor_precision_verifier as m


def test_nonmatches_do_not_include_own_score():
    rng=np.random.default_rng(7)
    y=np.tile(np.arange(11),5)
    z=rng.normal(size=(len(y),11))
    a,S=m.impostor(z,y)
    z[np.arange(len(y)),y]+=1000.
    b,B=m.impostor(z,y)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(S,B)
    for k in range(11):
        assert S[k,k]==pytest.approx(z[y!=k,k].var(ddof=1))


def test_conditional_precision_is_gaussian_prediction_residual():
    rng=np.random.default_rng(327)
    r=rng.normal(size=(11,11))
    P,_=m.precision(r@r.T)
    C=np.linalg.inv(P[0])
    x=rng.normal(size=(19,11))
    v=m.coordinates(x,np.zeros(11),P)
    for j in range(11):
        keep=np.arange(11)!=j
        coeff=np.linalg.solve(C[np.ix_(keep,keep)],C[keep,j])
        sd=np.sqrt(C[j,j]-coeff@C[keep,j])
        np.testing.assert_allclose((x[:,j]-x[:,keep]@coeff)/sd,v[:,j,0],atol=1.e-10)
    shifted=m.coordinates(x+np.arange(len(x))[:,None],np.zeros(11),P)
    np.testing.assert_allclose(v[:,:,2:],shifted[:,:,2:],atol=1.e-10)


def test_learned_reference_respects_permutation():
    rng=np.random.default_rng(5)
    y=np.tile(np.arange(11),5)
    z=rng.normal(size=(len(y),11))
    z[np.arange(len(y)),y]+=1.5
    x=rng.normal(size=(4,11))
    ix=rng.permutation(11)
    score,arm=m.predict(x,m.fit(z,y)[0])
    other,name=m.predict(x[:,ix],m.fit(z[:,ix],np.argsort(ix)[y])[0])
    np.testing.assert_allclose(score,other,atol=1.e-10)
    np.testing.assert_allclose(arm[:,ix],name,atol=1.e-10)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_ipr_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
