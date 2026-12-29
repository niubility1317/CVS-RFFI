import numpy as np
import pytest
from experiments.osr import aligned_roster_signature as runner,roster_signature_verifier as m


def test_isotropic_special_case_and_additive_invariance():
    g=np.random.default_rng(13)
    n=11
    z=g.normal(size=(55,n))
    y=np.tile(np.arange(n),5)
    C=np.eye(n)
    P=C-C.mean(1)
    c,valid=m.cosines(z,np.zeros(n),P,C)
    np.testing.assert_allclose(c,m.direction.positions(z)[0],atol=1.e-9)
    shift=m.conditional_shift(c[np.arange(55),y],np.ones(55,dtype=bool),n-1,n)
    assert shift==pytest.approx(m.direction.estimate(z,y),abs=1.e-8)
    altered=m.cosines(1.8*z+g.normal(size=(len(z),1)),np.zeros(n),P,C)[0]
    np.testing.assert_allclose(c,altered,atol=1.e-9)


def test_signature_uses_deleted_response_for_estimating_shift():
    g=np.random.default_rng(14)
    n=6
    z=g.normal(size=(30,n))
    y=np.tile(np.arange(n),5)
    (mu,fields),log=m.fit(z,y)
    P,_,_,_=fields[0]
    actual=[]
    for j in range(len(z)):
        keep=(y==y[j])&(np.arange(len(z))!=j)
        template=z[keep].mean(0,keepdims=True)-mu
        actual.append(m.cosines(z[j:j+1],mu,P,template)[0].item())
    assert log[0]['deleted']==pytest.approx(np.mean(actual),abs=1.e-10)
    assert log[1]['deleted']==pytest.approx(log[1]['complete'],abs=1.e-10)


def test_complete_dictionary_renaming_preserves_mixture():
    g=np.random.default_rng(15)
    y=np.tile(np.arange(6),5)
    z=g.normal(size=(30,6))
    z[np.arange(30),y]+=1.
    q=g.normal(size=(10,6))
    p=g.permutation(6)
    a,b=m.project(m.fit(z,y)[0],q)
    c,d=m.project(m.fit(z[:,p],np.argsort(p)[y])[0],q[:,p])
    np.testing.assert_allclose(a,c,atol=1.e-8)
    np.testing.assert_allclose(b[:,p],d,atol=1.e-8)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_pattern_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
