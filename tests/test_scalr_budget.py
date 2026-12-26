import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_budget_run as run
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates
from experiments.pamf_phase2_practical.milkr.scalr_budget import Budget, groups, subset
from tests.test_milkr_adaptive_residual import example, fixed


def test_matrix():
    cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/pamf_phase2_scalr_budget_20261226.json').read_text())
    run.check(cfg)
    for change in (dict(paths=['S1Q1']),dict(restoration=True),dict(units=cfg['units'][:-1]),
                   dict(sessions=[0,5,10,20])):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**change))
    assert run.arms(5,20)=={'R42','forward','reverse','published'}
    assert run.arms(5,10)=={'R42','forward'}


def test_blocks_and_reverse():
    for k in [1,5,10,20]:
        y = np.repeat(np.arange(26),k)
        bags = groups(y,k)
        np.testing.assert_array_equal(np.sort(np.concatenate(bags)),np.arange(len(y)))
        for block in bags:
            np.testing.assert_array_equal(y[block],np.repeat(np.arange(26),min(5,k)))
        steps = [run.groups_for_order(k,lo,n) for lo,n in zip(run.SESSIONS,run.SESSIONS[1:])]
        taken = np.concatenate([p for _,p in steps])
        np.testing.assert_array_equal(y[taken],np.repeat(np.arange(25,5,-1),k))
        assert len(set(taken))==20*k


@pytest.mark.parametrize('k',[1,5,10])
def test_physical_prefix_and_reload(k,tmp_path):
    rng = np.random.default_rng(173)
    names = tuple(map(str,range(8)))
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    y = np.repeat(np.arange(8),k)
    ids = np.array([f'obs{j}' for j in range(len(y))])
    features = dict(example(514,len(y)),observed_iq=rng.normal(size=(len(y),2,256)))
    query = dict(example(113,3),observed_iq=rng.normal(size=(3,2,256)))
    state = None
    for lo,hi in [(0,6),(6,8)]:
        rows = slice(k*lo,k*hi)
        x = subset(features,rows)
        if lo:
            reused = ids[rows].copy()
            reused[0] = ids[0]
            with pytest.raises(ValueError):
                Budget.extend(state,k,names[lo:hi],x,y[rows],reused,rule,str(hi))
        state = Budget.extend(state,k,names[lo:hi],x,y[rows],ids[rows],rule,str(hi))
        state.save_delta(tmp_path,x,y[rows],ids[rows])
        scores = state.evaluate(query)
        np.testing.assert_allclose(scores[0],state.predict_one(subset(query,slice(0,1)))['scores'],atol=1e-8)
        details = candidates(state,subset(query,slice(0,1)))
        np.testing.assert_allclose(scores[0],details['scores'],atol=1e-8)
        assert details['arrival_start']==(lo or None) and not details['rejection_enabled']
        assert details['block_raw_scores'].shape==(max(1,k//5),hi)
        assert details['local_distances'].shape==(hi,)
        if lo:
            np.testing.assert_allclose(np.ptp(scores[:,:lo]-before,axis=1),0.,atol=1e-8)
        before = scores
    loaded = Budget.load(tmp_path,n=2)
    np.testing.assert_allclose(loaded.evaluate(query),scores,atol=1e-8)
