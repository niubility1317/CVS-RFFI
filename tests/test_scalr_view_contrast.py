from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_pooled_run as run
from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import SharedBudget
from experiments.pamf_phase2_practical.milkr.scalr_view_contrast import ViewMetric,OneShot,descriptions
from tests.test_milkr_adaptive_residual import example,fixed


def test_do_not_borrow_other_support_budgets_or_later_states():
    path=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_one_view_20261230.json'
    cfg=json.loads(path.read_text())
    run.check(cfg)
    for key in ('reference','budget_parent','aligned','seed','primary','gate','arms'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:'wrong'}))
    cfg['units'][0]['k']=5
    with pytest.raises(ValueError):
        run.check(cfg)
    with pytest.raises(ValueError):
        run.methods(5,cfg)


def test_view_metric_matches_direct_inverse_and_uses_only_authorized_donors():
    rng=np.random.default_rng(17)
    source=rng.normal(size=(11,4,13))
    target=rng.normal(size=(8,4,13))
    donors=np.arange(11)<6
    x=ViewMetric.fit(source,donors)
    a,raw=x.match(target)
    m=source.mean(1)
    d=(source[donors]-m[donors,None]).reshape(-1,13)
    lam=.1*np.sum(d*d)/(6*3)
    op=np.linalg.inv(d.T@d+lam*np.eye(13))
    center=m[donors].mean(0)
    q=target.mean(1)-center
    v=m-center
    scale=lambda b:np.sqrt(np.sum((b@op)*b,1))
    expected=(q@op@v.T)/(scale(q)[:,None]*scale(v)[None])
    np.testing.assert_allclose(a,expected,atol=1.e-10)
    source[6:]*=10
    y=ViewMetric.fit(source,donors)
    np.testing.assert_allclose(y.match(target)[0][:,:6],a[:,:6])
    stable=np.repeat(source[:,:1],4,axis=1)
    projected,unchanged=ViewMetric.fit(stable,donors).match(target)
    np.testing.assert_allclose(projected,unchanged,atol=1.e-12)
    assert not np.allclose(a,raw)


def test_two_descriptions_are_still_one_physical_support(tmp_path):
    rng=np.random.default_rng(72)
    iq=rng.normal(size=(30,2,256)).astype('f')
    bank=[dict(example(i,30),observed_iq=iq) for i in (58,89)]
    def take(a,b):
        return tuple({k:v[a:b] for k,v in f.items()} for f in bank)
    original=None
    splits=tuple(f'prefix{n}' for n in run.SESSIONS)
    count=0
    for sid,n in zip(splits,run.SESSIONS,strict=True):
        names=[f'T-{j}' for j in range(count,n+6)]
        new=take(count,n+6)
        labels=np.arange(count,n+6)
        original=SharedBudget.extend(original,1,names,new,labels,labels.astype(str),
                                     dict(fixed(),ridge=.001),sid)
        original.save_delta(tmp_path/f'support-{n}.npz',*new)
        state=OneShot.prepare(original)
        assert len(state.registration.ids)==n+6
        count=n+6
        a,b=take(26,30)
        out=state.evaluate(a,b)
        direct=original.evaluate(a,b)
        np.testing.assert_allclose(out['pooled'],direct['pooled'])
        np.testing.assert_allclose(out['raw'],direct['raw'])
        np.testing.assert_array_equal(out['view_new'].argmax(1)<6,out['pooled'].argmax(1)<6)
        with pytest.raises(ValueError):
            state.predict_one(a,b)
        loaded=OneShot.load(tmp_path,n,splits)
        for i in (3,0,3):
            one=loaded.predict_one(*take(26+i,27+i))
            np.testing.assert_allclose(out['view_metric'][i],one['scores'],atol=1.e-8)
            np.testing.assert_allclose(out['view_direct'][i],one['direct'],atol=1.e-8)
    with pytest.raises(ValueError):
        descriptions(np.zeros((1,3,8)))
