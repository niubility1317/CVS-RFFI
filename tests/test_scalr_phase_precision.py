import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_pooled_run as run
from experiments.pamf_phase2_practical.milkr.scalr_phase_precision import (
    PhasePrecision,measure,circular,ph)
from tests.test_milkr_adaptive_residual import example,fixed


def test_circular_density_has_unit_mean_and_no_phase_wrap_jump():
    angle=2*np.pi*np.arange(65536)/65536
    for s in (.003,.08,2.):
        d=abs(np.exp(1j*angle)-1)
        values=circular(d,s)
        np.testing.assert_allclose(values.mean(),1.,atol=1.e-8)
        np.testing.assert_allclose(values[1],values[-1],atol=1.e-8)
        assert values[0]>values[len(angle)//2]


def test_phase_precision_relative_to_signal_not_global_rotation():
    rng=np.random.default_rng(451)
    seq=rng.normal(size=(12,20))+1j*rng.normal(size=(12,20))
    x=np.tile(seq,(1,13))[:,:256]
    x+=(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))*.05
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    profile=ph.parent.Profile.fit(x)
    lag,template=ph.correlations(x,profile)
    op=SimpleNamespace(delays=profile.delays,window=profile.window,lags=lag,template=template)
    u,s=measure(x,op)
    phase,spread=measure(x*np.exp(1j*rng.normal(size=(len(x),1))),op)
    np.testing.assert_allclose(u,phase,atol=1.e-9)
    np.testing.assert_allclose(s,spread,atol=1.e-9)
    assert np.all((s>0)&(s<2))
    op.template[:]=0.
    assert np.all(measure(x,op)[1]==2.)


def test_correlations_are_frozen_per_prefix_and_packet(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_phase_uncertainty_20261230.json').read_text())
    run.check(cfg)
    for key in ('budget_parent','reference','units','primary','seed','arms','gate','alignment'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:None}))
    with pytest.raises(ValueError):
        run.methods(5,cfg)
    iq=np.random.default_rng(132).normal(size=(30,2,256)).astype('f')
    bank=[dict(example(i,30),observed_iq=iq) for i in (4,7)]
    def take(a,b):
        return tuple({k:v[a:b] for k,v in f.items()} for f in bank)
    state=None
    start=0
    splits=[f'prefix{n}' for n in run.SESSIONS]
    for n,sid in zip(run.SESSIONS,splits,strict=True):
        y=np.arange(start,n+6)
        pair=take(start,n+6)
        state=run.SharedBudget.extend(state,1,[f'T-{j}' for j in y],pair,y,y.astype(str),
                                     dict(fixed(),ridge=.001),sid)
        state.save_delta(tmp_path/f'support-{n}.npz',*pair)
        reg=PhasePrecision.prepare(state)
        if start==0:
            anchor=reg.original
        np.testing.assert_array_equal(reg.original.operator.template,anchor.operator.template)
        np.testing.assert_allclose(reg.original.typical,anchor.typical)
        a,b=take(26,30)
        result=reg.evaluate(a,b)
        assert set(cfg['arms'])==set(result)
        if n==0:
            np.testing.assert_allclose(result['precision'],result['precision_six'])
        assert np.isfinite(result['precision']).all()
        with pytest.raises(ValueError):
            reg.predict_one(a,b)
        loaded=PhasePrecision.load(tmp_path,n,splits)
        item=loaded.predict_one(*take(28,29))
        np.testing.assert_allclose(item['scores'],result['precision'][2],atol=1.e-8)
        np.testing.assert_allclose(item['direct'],result['precision_direct'][2],atol=1.e-8)
        start=n+6
