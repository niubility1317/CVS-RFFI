import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_pagr_legacy as panel
from experiments.pamf_phase2_practical.scalr_dura_pair import scores
from experiments.pamf_phase2_practical.scalr_registration import Registration
from tests.test_milkr_adaptive_residual import example,fixed


def test_historical_only_and_paired_splits():
    f=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_pagr_legacy_20261228.json'
    cfg=json.loads(f.read_text())
    panel.check(cfg)
    bad=copy.deepcopy(cfg)
    bad['units'][-1]['splits'][0]='wrong'
    for variant in [bad,dict(cfg,arms=['S0Q0','S1Q1']),dict(cfg,scope='formal'),
                    dict(cfg,alignment=dict(cfg['alignment'],window=[24,280])),
                    dict(cfg,units=cfg['units'][:-1]),dict(cfg,recipe=['other'])]:
        with pytest.raises(ValueError):
            panel.check(variant)
    with pytest.raises(ValueError):
        panel.bind(cfg,{'data_root':'wrong'},None,cfg['units'][0])


def test_factorial_input_routing(monkeypatch):
    x=np.ones((2,2,256),dtype=np.float32)
    def map0(reader,bridge,engine,columns,iq,batch,include_wave):
        assert engine is None and not include_wave
        return {'neural':iq}
    monkeypatch.setattr(panel,'mapping',map0)
    monkeypatch.setattr(panel,'restore',lambda g,z,n:z*2)
    for name,k,v in [('PGT2',2,2),('S0Q0',1,1),('PGT2_F',2,1),('PGT2_W',1,2)]:
        model=None if name=='S0Q0' else object()
        a=panel.encode(None,None,model,None,x,2,path=name,include_wave=True)
        np.testing.assert_array_equal(a['neural'],k*x)
        np.testing.assert_array_equal(a['observed_iq'],v*x)
    with pytest.raises(ValueError):
        panel.encode(None,None,None,None,x,2,path='PGT2',include_wave=True)


def test_pgt2_state_with_physical_branch(tmp_path):
    rng=np.random.default_rng(44)
    f=dict(example(51,55),observed_iq=rng.normal(size=(55,2,256)))
    names=list(map(str,range(11)))
    y=np.repeat(np.arange(11),5)
    ids=np.array([f'a{i}' for i in range(55)])
    def take(i,j):
        return {k:v[i:j] for k,v in f.items()}
    state=Registration.start(names[:6],take(0,30),y[:30],ids[:30],path='PGT2_W',version='a',
                             fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))),readout='neighbor')
    state=state.append(names[6:],take(30,55),y[30:],ids[30:],version='b')
    assert state.methods[-1].path=='PGT2_W'
    np.testing.assert_allclose(state.predict_one(take(0,1))['scores'],scores(state,take(0,3))[0],atol=1e-8)
    with pytest.raises(ValueError):
        state.predict_received(np.ones((2,256),np.float32),reader=None,bridge=None,source_classes=names)
