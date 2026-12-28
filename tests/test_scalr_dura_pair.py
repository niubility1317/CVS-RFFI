from pathlib import Path
import json
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_dura_pair as pair
from experiments.pamf_phase2_practical import scalr_dura_score as score
from tests.test_milkr_adaptive_residual import example,fixed


def test_pair_plan_and_isolation(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_dura_pair_20261228.json').read_text())
    pair.check(cfg)
    for patch in (dict(arms=['S0Q0']),dict(shots=10),dict(alignment={}),dict(units=cfg['units'][:1])):
        with pytest.raises(ValueError):
            pair.check(dict(cfg,**patch))
    with pytest.raises(ValueError):
        pair.predict_arm(cfg,{},tmp_path,{},'S1Q1',None,None,None,None)
    with pytest.raises(FileNotFoundError):
        score.score(cfg,{},tmp_path)


def test_restored_support_and_query(tmp_path):
    rng=np.random.default_rng(44)
    f=dict(example(51,55),observed_iq=rng.normal(size=(55,2,256)))
    names=list(map(str,range(11)))
    y=np.repeat(np.arange(11),5)
    ids=np.array([f'a{i}' for i in range(55)])
    def take(i,j):
        return {k:v[i:j] for k,v in f.items()}
    def start(key):
        return pair.Registration.start(names[:6],take(0,30),y[:30],ids[:30],path='S1Q1',version='a',
                                       fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))),readout=key)
    with pytest.raises(ValueError):
        start('align')
    state=start('neighbor')
    for n in (0,5):
        if n:
            state=state.append(names[6:],take(30,55),y[30:],ids[30:],version='b')
            state.policies[-1].save(tmp_path/f'resample-{n}.npz')
            state.corrections[-1].save(tmp_path/f'pressure-{n}.npz')
        state.methods[-1].save(tmp_path/f'local-{n}.npz')
        state.waves[-1].save(tmp_path/f'wave-{n}.npz')
        state.frontiers[-1].save(tmp_path/f'neighbor-{n}.npz')
    reload=pair.Registration.load(tmp_path,n=5,readout='neighbor',policy_dir=tmp_path,
                                  correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    assert reload.methods[-1].path=='S1Q1'
    a=pair.scores(state,take(0,3))
    np.testing.assert_allclose(reload.predict_one(take(0,1))['scores'],a[0],atol=1e-8)
    with pytest.raises(ValueError):
        state.predict_received(np.ones((2,256),np.float32),reader=None,bridge=None,source_classes=names)
