import numpy as np
import pytest

from experiments.osr.contrast_space import (ARMS,ContrastSpace,comparison,fit_bank,project,RANK,QUIET)
from experiments.osr.held_score import load


def test_posterior_matches_scalar_marginal_and_has_no_query_feedback():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(6,5,2,2,RANK+QUIET))
    q = rng.normal(size=(3,2,2,RANK+QUIET))
    prior = np.zeros((2,2,RANK))
    prior[:,1,0] = 2.
    actual = comparison(x,q,prior,False)
    assert np.allclose(actual[0],0.)
    terms = []
    for f in range(2):
        obs = x[:,:,f,1,0]
        w = (np.sum((obs-obs.mean(1)[:,None])**2)+24)/(6*4+24)
        a = 10/(w+10)
        diff = q[0,f,1,0]-obs.mean()
        var = w*(1+a/5)
        terms.append(.5*(np.log((w+2)/var)+diff**2/(w+2)-
                         (diff-a*(obs[1].mean()-obs.mean()))**2/var))
    assert actual[1,0,1]==pytest.approx(np.mean(terms))
    np.testing.assert_allclose(comparison(x,q,prior,True)[:,0],comparison(x,q[:1],prior,True)[:,0])


def test_matched_feature_population_and_single_record_update(tmp_path):
    rng = np.random.default_rng(67)
    x = rng.normal(size=(192,50))
    rx = np.repeat([1,3],96)
    y = np.tile(np.repeat(np.arange(6),16),2)
    params = fit_bank(x,x,rx,y)
    np.testing.assert_allclose(params['prior'][:,0],params['prior'][:,1])
    params['basis'] = np.pad(params['basis'],((0,0),(0,0),(0,462),(0,0)))
    batch = rng.normal(size=(11,5,21,320))
    old = ContrastSpace.register(batch[:6],params=params)
    new = ContrastSpace.register(batch[6:],old)
    with pytest.raises(ValueError):
        ContrastSpace.register(batch[6:],old,params=params)
    new.save(tmp_path/'m.npz')
    state = ContrastSpace.load(tmp_path/'m.npz')
    q = rng.normal(size=(3,21,320))
    s = state.scores(q)[0]
    np.testing.assert_allclose(s[:,0],s[:,1])
    np.testing.assert_allclose(s[:,-1],s[:,-2])
    assert np.all(s[:,-1]<=s[:,ARMS.index('outside_quality')])
    assert state.verify_one(q[0],1)['margin']==pytest.approx(s[0,-1])


def test_novel_scoring_waits_for_registration_paths(tmp_path):
    with pytest.raises(FileNotFoundError,match='status.json'):
        load(tmp_path)
