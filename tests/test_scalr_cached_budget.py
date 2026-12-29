"""Equivalence of the single-packet readout across noninterchangeable support blocks."""
import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import SharedBudget,PreparedBudget
from tests.test_milkr_adaptive_residual import example,fixed


@pytest.mark.parametrize('k',[5,10,20])
def test_projection_matches_separate_blocks_and_leave_one_prefix(k):
    # The two extra identities exercise the five-stage registration path.
    rng=np.random.default_rng(168+k)
    names=tuple(f'device-{j}' for j in range(11))
    ids=np.asarray([f'packet-{j}' for j in range(11*k)])
    total=len(ids)+3
    iq=rng.normal(size=(total,2,256)).astype('f')
    features=[dict(example(seed,total),observed_iq=iq) for seed in (21,77)]
    def part(a,b):
        return tuple({key:value[a:b] for key,value in g.items()} for g in features)
    bank=None
    for lo,hi in [(0,6),(6,8),(8,11)]:
        labels=np.repeat(np.arange(lo,hi),k)
        bank=SharedBudget.extend(bank,k,names[lo:hi],part(k*lo,k*hi),labels,ids[k*lo:k*hi],
                                 dict(fixed(),ridge=.001),'prefix'+str(hi))
        state=PreparedBudget.prepare(bank)
        assert state.projection_bytes>0 and len(state.blocks)==k//5
        q=part(len(ids),total)
        with pytest.raises(ValueError):
            state.predict_one(*q)
        ref=bank.evaluate(*q)
        for j in [0,2,1,0]:
            got=state.predict_one(*part(len(ids)+j,len(ids)+j+1))
            expected=bank.packet_result({k:a[j:j+1] for k,a in ref.items()})
            for key in ('direct','raw','restored','scores','margin'):
                np.testing.assert_allclose(got[key],expected[key],rtol=1.e-8,atol=1.e-8)
            for key in ('classes','candidate_order','winner','coordinate_version'):
                assert got[key]==expected[key]
            if hi>6:
                np.testing.assert_allclose(got['group_margin'],expected['group_margin'],atol=1.e-8)


def test_timing_scope_and_truth_isolation(tmp_path):
    import json
    from pathlib import Path
    from experiments.pamf_phase2_practical import scalr_ready_budget as job
    from experiments.pamf_phase2_practical.scalr_ready_score import score,summary

    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_ready_budget_20261230.json').read_text())
    job.check(cfg)
    for key in ('unit_counts','sampler_seed','source','seed','sessions','units','reference','gate'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING","truth_read":false}')
    with pytest.raises(ValueError,match='before prediction freeze'):
        score(cfg,{},tmp_path)

    t=np.asarray([1.,2.,3.])
    v=summary([dict(ref=t,fast=t/2,front=t[::-1],rank_changed=t*0,allclose=t**0,max_error=t*0)])
    assert v['faster']==3 and v['ratio']==2 and v['ref_total_p95']==4000


def test_rank_ties_respect_public_name_order():
    from experiments.pamf_phase2_practical.scalr_ready_budget import compare
    names=tuple('zyxwvu')
    z=np.ones(6)
    a=dict(winner='u',classes=names,coordinate_version='p',candidate_order=tuple(range(5,-1,-1)),
           scores=z,direct=z,raw=z,restored=z,margin=0.,group_margin=None)
    out=compare(a,a)
    assert out['pooled']==out['ref_pooled']==5
    assert out['rank_changed']==0 and out['max_error']==0
    with pytest.raises(ValueError):
        compare(a,dict(a,coordinate_version='m'))
