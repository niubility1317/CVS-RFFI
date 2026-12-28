import copy
import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_dual as run
from experiments.pamf_phase2_practical import scalr_dual_score as sc
from experiments.pamf_phase2_practical.milkr import scalr_pagr_fusion as fusion
from tests.test_milkr_adaptive_residual import fixed,example


def test_wrong_roles_window_and_early_truth(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_dual_20261228.json').read_text())
    run.check(cfg)
    bad=copy.deepcopy(cfg)
    bad['units'][-1]['splits']=bad['units'][2]['splits']
    for variant in [bad,dict(cfg,aligned=cfg['legacy']),dict(cfg,shots=10),dict(cfg,units=cfg['units'][:3])]:
        with pytest.raises(ValueError):
            run.check(variant)
    with pytest.raises(FileNotFoundError):
        sc.score(cfg,{},tmp_path)


def test_gate_no_self_and_no_query_norm():
    rng=np.random.default_rng(0)
    y=np.repeat(np.arange(6),5)
    x=rng.normal(size=(3,30,30))
    a=fusion.fit_gates(x,y)
    x[:,np.arange(30),np.arange(30)]=1e5
    b=fusion.fit_gates(x,y)
    for g in fusion.GATES:
        np.testing.assert_allclose(a[g].coef,b[g].coef)
        assert a[g].cutoff==b[g].cutoff
    with pytest.raises(ValueError):
        fusion.fit_gates(x,y[:-1])


def test_two_states_and_frozen_single(tmp_path):
    rng=np.random.default_rng(44)
    wave=rng.normal(size=(55,2,256))
    names=list(map(str,range(11)))
    ids=np.array([f'id_{i}' for i in range(55)])
    y=np.repeat(np.arange(11),5)
    states=[]
    for seed,path,side in [(17,'S0Q0','raw'),(18,'PGT2_F','pagr')]:
        features=dict(example(seed,55),observed_iq=wave)
        def take(i,j):
            return {k:v[i:j] for k,v in features.items()}
        s=run.Registration.start(names[:6],take(0,30),y[:30],ids[:30],path=path,version='v0'+path,
                                  fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))),readout='neighbor')
        states.append((s,s.append(names[6:],take(30,55),y[30:],ids[30:],version='v1'+path)))
    for n,pair in zip((0,5),zip(*states)):
        state=fusion.Dual.fit(*pair,True)
        state.save(tmp_path,n)
    loaded=fusion.Dual.load(tmp_path,5)
    query=rng.normal(size=(3,2,256))
    a,b=[dict(example(v,3),observed_iq=query) for v in (1,2)]
    values,gates=state.predict(a,b)
    single,sg=loaded.predict(*[{k:v[:1] for k,v in f.items()} for f in (a,b)])
    for x,r in ((values,single),(gates,sg)):
        for k in x:
            np.testing.assert_allclose(x[k][:1],r[k],atol=1e-7)
    with pytest.raises(ValueError):
        state.predict(a,dict(b,observed_iq=query+1))


def test_auc_ties():
    scores=np.array([0.,1.,0.,1.])
    hit=np.array([1,1,0,0],dtype=bool)
    w=hit/2
    assert sc.area(scores,w,(~hit)/2)==50.
    assert sc.area(hit.astype(float),w,(~hit)/2)==100.
