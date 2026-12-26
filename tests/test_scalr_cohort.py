import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_cohort as m
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_five_fold_policy_is_stage_bound_and_inductive(tmp_path):
    f = example(842,80)
    names = tuple(map(str,range(16)))
    y = np.repeat(np.arange(16),5)
    ids = np.array([f'r{i}' for i in range(len(y))])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    heads, policies = [], []
    for start,end in [(0,30),(30,55),(55,80)]:
        sl = slice(start,end)
        h = m.loc.Step.register(names[:end//5],take(f,sl),y[sl],ids[sl],'S0Q0',str(end),rule,heads)
        heads.append(h)
        if not start:
            policies.append(None)
            continue
        policy = m.Policy.fit(heads)
        assert 0<=policy.cap<=1 and policy.valid<=end
        path = tmp_path/f'{end}.npz'
        m.save(path,policy,str(end))
        with pytest.raises(ValueError):
            m.load(path,'another-version')
        policies.append(m.load(path,str(end)))
        q = example(501,7)
        values = m.infer(heads,policies,q)[0]
        assert set(values)==set(m.NAMES)
        v = m.predict_one(heads,policies,take(q,slice(0,1)))
        np.testing.assert_allclose(values['cohort'][0],v['scores'],atol=1e-8)
        with pytest.raises(ValueError):
            m.predict_one(heads,policies,q)


def test_holdout_safety_only_downweights_positive_history_step():
    current = np.array([[1.,0,0,0,0,0,1.01,0,0],[0,0,0,0,0,1.,1.01,0,0]])
    prev = current[:,:6]
    full = m.Policy(np.r_[2.,np.zeros(7)],0.,0,0,0,0)
    result = full.apply(current,current,current,prev)
    assert np.all(result['bidirectional'].argmax(1)<6)
    assert np.all(result['cohort'].argmax(1)>=6)
