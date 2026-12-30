import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_pooled_run as run
from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import SharedBudget
from experiments.pamf_phase2_practical.milkr.scalr_joint_residual import (
    ALL_MODES, block_indices, directions)
from experiments.pamf_phase2_practical.milkr.scalr_protected_budget import (
    ARMS, ProtectedBudget, interleave)
from experiments.pamf_phase2_practical.scalr_pooled_score import score
from tests.test_milkr_adaptive_residual import example, fixed


def test_only_predeclared_budgets_and_truth_after_freeze(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_protected_budget_20261230.json').read_text())
    run.check(cfg)
    for key in ('units','arms','primary','solver','gate','seed','budget_parent','aligned'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:None}))
    for k in ([1,5],[20,10],[10],[20],[]):
        with pytest.raises(ValueError):
            run.check(dict(cfg,budgets=k))
    with pytest.raises(ValueError):
        run.methods(5,cfg)
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Only frozen'):
        score(cfg,{},tmp_path)


@pytest.mark.parametrize('k',[10,20])
def test_donor_masks_agree_with_explicit_centered_scatter(k):
    x=np.random.default_rng(712).normal(size=(8*k,9))
    counts=np.full(8,k)
    blocks=[block_indices(counts,i) for i in range(k//5)]
    np.testing.assert_array_equal(interleave([x[b] for b in blocks]),x)
    np.testing.assert_array_equal(interleave(blocks),np.arange(8*k))
    y=np.arange(len(x))//k
    for j,ix in enumerate(blocks):
        w,b=directions(x@x.T,counts,j,separate=True)
        origin=x[ix].mean(0)
        for key in ('new_data','old_data'):
            full=[x[y==i] for i in range(8)]
            local=x[ix].reshape(8,5,-1)
            rows=[full[i] if (i>=6)==(key=='new_data') else local[i] for i in range(8)]
            scatter=4*sum(np.cov(z,rowvar=False,ddof=1) for z in rows)
            tau=.1*np.trace(scatter)/32
            delta=np.array([row.mean(0) for row in rows])-origin
            weights=tau*np.linalg.solve(scatter+tau*np.eye(9),delta.T)
            weights/=np.sqrt((delta.T*weights).sum(0))
            pos=ALL_MODES.index(key)
            np.testing.assert_allclose(x@x.T@w[pos]-b[pos],(x-origin)@weights,atol=1.e-8)


@pytest.mark.parametrize('k',[10,20])
def test_actual_stages_match_cached_baseline_and_reload(tmp_path,k):
    n=8*k
    iq=np.random.default_rng(148).normal(size=(n+2,2,256)).astype('f')
    features=tuple(dict(example(i,len(iq)),observed_iq=iq) for i in (20,73))
    def pair(sl):
        return tuple({key:t[sl] for key,t in f.items()} for f in features)
    names=tuple(f'tx{j}' for j in range(8))
    ids=np.array([f's{j}' for j in range(n)])
    state=None
    for i,j in [(0,6),(6,8)]:
        fresh=pair(slice(i*k,j*k))
        state=SharedBudget.extend(state,k,names[i:j],fresh,np.repeat(np.arange(i,j),k),
                                  ids[i*k:j*k],dict(fixed(),ridge=.001),str(j))
        state.save_delta(tmp_path/f'support-{j-6}.npz',*fresh)
        obj=ProtectedBudget.prepare(state)
        q=pair(slice(n,None))
        scores=obj.evaluate(*q)
        assert set(scores)==set(ARMS)
        with pytest.raises(ValueError):
            obj.predict_one(*q)
        for target,ref in [('rank_paired','pooled'),('rank_direct','pooled_direct'),
                           ('share_old','pooled'),('share_new','pooled')]:
            np.testing.assert_array_equal(scores[target][:,:6],scores[ref][:,:6])
            np.testing.assert_array_equal(np.sort(scores[target],axis=1),np.sort(scores[ref],axis=1))
        prior=obj.base.predict_one(*pair([n]))
        for key,ref in [('scores','pooled'),('direct','pooled_direct'),('raw','raw'),('restored','pagr')]:
            np.testing.assert_allclose(prior[key],scores[ref][0],atol=1.e-8)
    reloaded=ProtectedBudget.load(tmp_path,2,['6','8'])
    one=reloaded.predict_one(*pair([n+1]))
    for key,arm in [('scores','rank_paired'),('direct','rank_direct'),('anchor_scores','pooled'),
                    ('evidence_scores','free_paired'),('raw','raw'),('restored','pagr')]:
        np.testing.assert_allclose(one[key],scores[arm][1],atol=1.e-8)
    a,b=pair([n+1])
    change=pair([n])[1]
    change['observed_iq']=a['observed_iq']
    np.testing.assert_allclose(one['direct'],reloaded.predict_one(a,change)['direct'],atol=1.e-8)
