import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_pooled_run as run
from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import SharedBudget, Gallery
from experiments.pamf_phase2_practical.scalr_pooled_score import score


def panel():
    f=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_pooled_budget_20261230.json'
    return json.loads(f.read_text())


def test_matrix_order_and_source_cannot_change():
    cfg=panel()
    run.check(cfg)
    for k in ('sessions','parent','reference','seed','paths','source_data','aligned','gate','units'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:'other'}))
    for key in ('k','parent_splits','episode','rx','mode','capsule_id'):
        wrong=panel()
        wrong['units'][0][key]='other'
        with pytest.raises(ValueError):
            run.check(wrong)


def test_no_future_or_duplicate_support():
    y=np.repeat(np.arange(6),5)
    for k,n,ids in [(5,6,[0]*30),(5,8,range(30)),(10,6,range(30)),(1,6,range(6))]:
        with pytest.raises(ValueError):
            SharedBudget.extend(None,k,range(n),({},{}),y,ids,{},'sid')


def test_gallery_held_old_transform_and_real_support_count():
    rng=np.random.default_rng(62)
    y=np.repeat(np.arange(8),5)
    x=rng.normal(size=(40,256))+1j*rng.normal(size=(40,256))
    r=rng.normal(size=(40,7,128))
    p=rng.normal(size=r.shape)
    base=Gallery.fit((x,r,p),y,5,True)
    x[30:]=rng.normal(size=(10,256))+1j*rng.normal(size=(10,256))
    changed=Gallery.fit((x,r,p),y,5,True)
    assert not np.allclose(base.profiles[0][1].transform,changed.profiles[0][1].transform)
    np.testing.assert_allclose(base.profiles[1][1].transform,changed.profiles[1][1].transform)
    np.testing.assert_allclose(base.profiles[1][1].weight,changed.profiles[1][1].weight)
    solo=Gallery.fit((x[:8],r[:8],p[:8]),np.arange(8),1,True)
    np.testing.assert_allclose(solo.profiles[0][1].weight,1/39)


def test_score_requires_complete_freeze(tmp_path):
    (tmp_path/'predictions_complete.json').write_text('{"status":"PENDING","truth_read":false}')
    with pytest.raises(ValueError):
        score({}, {}, tmp_path)


@pytest.mark.parametrize('single',[True,False])
def test_natural_and_common_complements_have_their_own_denominators(tmp_path,single):
    import csv
    path=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_one_view_20261230.json'
    cfg=json.loads(path.read_text()) if single else panel()
    units=[u for u in cfg['units'] if u['rx']=='1-1']
    cfg['units']=units
    truth=tmp_path/'score_only'/'P01'/'MIX03'
    truth.mkdir(parents=True)
    labels=np.repeat(np.arange(26),24)
    np.savez(truth/'1-1.npz',labels=labels,days=labels%2,scene_indices=labels%3)
    root=tmp_path/'outputs'
    for u in units:
        k=u['k']
        folder=run.leaf(root,u)
        folder.mkdir(parents=True)
        rows=[]
        for n in run.SESSIONS:
            ix=np.arange((n+6)*24).reshape(n+6,24)[:,k:].ravel()
            y=labels[ix]
            d={}
            for name in run.methods(k,cfg):
                d[name]=y
                d['old_'+name]=np.minimum(5,y)
                if n:
                    d['new_'+name]=np.maximum(6,y)
            np.savez(folder/f'pred-{n}.npz',ids=ix,names=np.arange(6+n),
                     coherence=np.ones(len(ix)),**d)
            rows.append(dict(n=n))
        (folder/'complete.json').write_text(json.dumps(dict(rows=rows,peak_mib=0,query_s=0)))
    (root/'predictions_complete.json').write_text('{"status":"ALL_PREDICTIONS_FIXED","truth_read":false}')
    score(cfg,dict(data_root=str(tmp_path)),root)
    with (root/'results'/'summary.csv').open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['arm']=='pooled' and r['classes']=='26']
    assert len(rows)==(1 if single else 8)
    if single:
        assert rows[0]['panel']=='natural' and int(rows[0]['k'])==1
    for r in rows:
        count=26*(4 if r['panel']=='common' else 24-int(r['k']))
        assert int(r['count'])==int(r['correct'])==count
        assert float(r['H'])==100 and float(r['loss'])==0
