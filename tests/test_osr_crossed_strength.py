import numpy as np
import pytest

from experiments.osr import crossed_strength as c, identity_mixture as m
from experiments.osr.score import methods


def test_strength_not_units_or_sign_is_swapped():
    rule=np.array([[0.,.5,-.5,.25,4.],[.12,-2.,-1.,4.,-.25]])
    changed=c.exchange(rule)
    np.testing.assert_array_equal(changed[:,:4],rule[:,:4])
    np.testing.assert_allclose(changed[:,4],[1.,-1.])
    np.testing.assert_allclose(c.exchange(changed),rule)
    rescaled=rule.copy()
    rescaled[0,1:3]*=3
    rescaled[0,3]*=9
    rescaled[0,4]/=3
    np.testing.assert_allclose(c.exchange(rescaled)[:,4],[1./3,-1.])
    rule[1,3:]=0.
    np.testing.assert_array_equal(c.exchange(rule)[:,4],0.)
    rule[0,3]=-1.
    with pytest.raises(ValueError):
        c.exchange(rule)


def test_independent_matches_and_versioned_reload(tmp_path):
    rng=np.random.default_rng(6301)
    x=rng.normal(size=(8,5,c.DEPTH,320)).astype('f')*.02
    for j,width in c.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    table=rng.normal(size=(4,139))*.01
    model=None
    for i,n in ((0,6),(6,8)):
        model=c.Membership.register(tuple('abcdefgh'[i:n]),tuple(map(str,range(5*i,5*n))),
                    x[i:n],model,params={'table':table} if not i else None,space=c.SPACE)
        path=tmp_path/f'{n}.npz'
        model.save(path)
        model=c.Membership.load(path)
        with pytest.raises(ValueError):
            m.Membership.load(path)
        scores,ev,w=model.gate.trace(x[0])
        rule=model.gate.params[f'mix_{n}']
        h=ev[:,n:2*n]
        raw=m.increments(h,w[:,1],rule)
        sd=np.sqrt(rule[:,3])
        d=np.abs(rule[:,4])*sd
        np.testing.assert_allclose(scores[:,[4,6]]-scores[:,3:4],raw[:,::2]*(d[::-1]/d),atol=1e-9)
        np.testing.assert_allclose(scores[:,4:]-scores[:,3:4],c.increments(h,w[:,1],rule),atol=1e-9)
        if i:
            np.testing.assert_array_equal(first,model.gate.params['mix_6'])
        first=model.gate.params['mix_6'].copy()
    assert methods({'verifier':'crossed_strength'})==(c.ARMS,c.PRIMARY)
    assert model.verify_one(x[0,0],space=c.SPACE)['margin']==pytest.approx(scores[0,7])
