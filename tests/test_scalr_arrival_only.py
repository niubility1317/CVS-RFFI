import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_milkr_adaptive_residual import example
from experiments.pamf_phase2_practical import scalr_arrival_run as run
from experiments.pamf_phase2_practical.milkr.scalr_arrival_only import ArrivalOnly,ARMS,STAGES
from experiments.pamf_phase2_practical.scalr_pooled_score import score


def config():
    return json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_arrival_only_20261230.json').read_text())


def test_no_old_or_repeated_physical_observation(tmp_path):
    cfg=config()
    run.check(cfg)
    for key in ('old_support','units','seed','aligned','reference','sessions','arms','gate'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:None}))
    p=tmp_path/'support_labels'
    p.mkdir()
    # Old support memory contains invalid values. No feature or label read should touch it.
    labels=np.repeat(np.arange(16),5)
    labels[:55]=-1
    np.save(p/'n.npy',labels)
    class OnlyArrivals:
        def __len__(self):
            return 80
        def __getitem__(self,ix):
            np.testing.assert_array_equal(ix,np.arange(55,80))
            return ix
    spec=dict(k=5,new_count=10,support_indices=list(range(80)),split_id='n')
    _,_,y=run.novel_rows(tmp_path,spec,5,OnlyArrivals(),OnlyArrivals())
    np.testing.assert_array_equal(y,np.repeat(np.arange(11,16),5))
    spec['support_indices'][-1]=0
    with pytest.raises(ValueError):
        run.novel_rows(tmp_path,spec,5,OnlyArrivals(),OnlyArrivals())


def test_incremental_rebuild_and_same_packet_isolation(tmp_path):
    rng=np.random.default_rng(765)
    iq=rng.normal(size=(103,2,256)).astype('f')
    data=[dict(example(j,103),observed_iq=iq) for j in (4,18)]
    def pair(lo,hi):
        return tuple({k:v[lo:hi] for k,v in f.items()} for f in data)
    names=tuple(f'name-{j}' for j in range(26))
    ids=tuple(f'ID-{j}' for j in range(100))
    with pytest.raises(ValueError):
        ArrivalOnly.append(None,names[:11],ids[:25],'bad',np.repeat(np.arange(5),5),*pair(0,25))
    state=None
    for a,b in zip((0,5,10),STAGES[1:],strict=True):
        labels=np.repeat(np.arange(6+a,6+b),5)
        features=pair(5*a,5*b)
        state=ArrivalOnly.append(state,names[:6+b],ids[5*a:5*b],str(b),labels,*features)
        assert len(state.ids)==5*b
        assert all(len(x)==5*b for x in state.records)
        np.testing.assert_allclose(np.sum(state.backgrounds,axis=1),1.)
        if b!=20:
            continue
        state.save(tmp_path/'support.npz')
        with pytest.raises(ValueError):
            ArrivalOnly.load(tmp_path/'support.npz','10')
        loaded=ArrivalOnly.load(tmp_path/'support.npz','20')
        f,g=pair(100,103)
        s=state.evaluate(f,g)
        assert set(s)==set(ARMS)
        for name in ARMS:
            assert s[name].shape==(3,26) and np.isfinite(s[name]).all()
        for i in (0,2,0):
            packet=loaded.predict_one(*pair(100+i,101+i))
            np.testing.assert_allclose(packet['scores'],s['cold_paired'][i],atol=1.e-8)
            np.testing.assert_allclose(packet['direct'],s['cold_direct'][i],atol=1.e-8)
        h=dict(g,teacher_probs=np.roll(g['teacher_probs'],2,axis=1))
        np.testing.assert_allclose(state.evaluate(f,h)['cold_direct'],s['cold_direct'])
        with pytest.raises(ValueError):
            state.predict_one(f,g)


def test_cold_accounting_requires_all_predictions_and_no_standard_old_support(tmp_path):
    cfg=config()
    u=cfg['units'][0]
    cfg['units']=[u]
    root=tmp_path/'predictions'
    dest=run.leaf(root,u)
    dest.mkdir(parents=True)
    lock=root/'predictions_complete.json'
    lock.write_text('{"status":"PREDICTING","truth_read":false}')
    with pytest.raises(ValueError,match='Only frozen'):
        score(cfg,{},root)
    path=tmp_path/'score_only'/u['pool']/u['episode']
    path.mkdir(parents=True)
    truth=np.repeat(np.arange(26),7)
    np.savez(path/(u['rx']+'.npz'),labels=truth,days=truth%2,scene_indices=truth%3)
    rows=[]
    for n in STAGES:
        ids=np.arange((n+6)*7).reshape(-1,7)[:,5:].ravel()
        y=truth[ids]
        values={k:y for k in ARMS}
        values.update({'old_'+k:np.minimum(y,5) for k in ARMS})
        if n:
            values.update({'new_'+k:np.maximum(y,6) for k in ARMS})
        np.savez(dest/f'pred-{n}.npz',ids=ids,names=np.arange(n+6),coherence=np.ones(len(ids)),**values)
        rows.append(dict(n=n,support=n*5,old_support=0))
    (dest/'complete.json').write_text(json.dumps(dict(rows=rows,peak_mib=0,query_s=0)))
    lock.write_text('{"status":"ALL_PREDICTIONS_FIXED","truth_read":false}')
    score(cfg,dict(data_root=str(tmp_path)),root)
    result=json.loads((root/'results/verdict.json').read_text())
    assert result['rows']==len(ARMS)*4 and result['stages']==4 and result['common_rows']==0
