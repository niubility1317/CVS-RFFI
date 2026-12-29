from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_native_run as run
from experiments.pamf_phase2_practical.milkr.scalr_native_refresh import (
    Registration,adjust,ARMS,BASE)
from experiments.pamf_phase2_practical.scalr_transfer_score import score


def test_native_panel_rejects_mismatched_evidence_and_early_truth(tmp_path):
    p=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_native_refresh_20261230.json'
    cfg=json.loads(p.read_text())
    run.check(cfg)
    for k in ('cached','reference','source','gate','osr','units','alignment','arms','primary','seed','recipe'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Truth unavailable'):
        score(cfg,{},tmp_path)


def test_new_scores_preserve_original_ranking_and_group_ties():
    rng=np.random.default_rng(721)
    s=rng.normal(size=(91,26))
    s[0,:]=0
    s[0,1]=s[0,8]=1
    out=adjust(s,rng.normal(size=s.shape))
    assert np.array_equal(s[0],out[0])
    assert np.array_equal(out[:,:6],s[:,:6])
    assert np.array_equal(out[:,6:].max(1),s[:,6:].max(1))
    assert np.array_equal(out.argmax(1)<6,s.argmax(1)<6)
    assert (out.argmax(1)!=s.argmax(1)).any()
    with pytest.raises(ValueError):
        adjust(s,s[:,:11])


def test_support_only_refresh_after_each_enrollment_and_single_packet(tmp_path):
    rng=np.random.default_rng(239)
    def features(n):
        return tuple(tuple(rng.normal(size=(n,k)).astype('f') for k in (24,36,18,12,27)) for _ in range(2))
    previous=None
    first=None
    for lo,hi in ((0,6),(6,11),(11,16),(16,26)):
        y=np.repeat(np.arange(lo,hi),5)
        names=[f'class-{i}' for i in range(lo,hi)]
        ids=np.arange(5*lo,5*hi).astype(str)
        x=rng.normal(size=(len(ids),2,256)).astype('f')
        sid='phase'+str(hi)
        f=features(len(ids))
        previous=Registration.extend(previous,names,ids,y,sid,x,f)
        if first is None:
            first=previous
        else:
            assert np.array_equal(previous.initial.template,first.full.template)
            assert np.allclose(previous.initial.bands.weight,first.full.bands.weight)
            assert all(np.allclose(a,b) for a,b in zip(previous.initial.sides[0].mean,first.full.sides[1].mean))
        path=tmp_path/(sid+'.npz')
        previous.save(path)
        restored=Registration.load(path,previous.names,previous.ids,sid)
        with pytest.raises(ValueError):
            Registration.load(path,previous.names,previous.ids[::-1],sid)
        with pytest.raises(ValueError):
            Registration.load(path,previous.names,previous.ids,sid+'x')
        q=rng.normal(size=(9,2,256)).astype('f')
        v=features(9)
        logits=tuple(rng.normal(size=(9,hi)) for _ in range(4))
        all_scores=previous.evaluate(q,v,*logits)
        assert tuple(all_scores)==ARMS[len(BASE):]
        direct=restored.evaluate(q,v,*logits)
        assert all(np.allclose(direct[k],a) for k,a in all_scores.items())
        result={}
        for j in (0,5,2,0):
            partial=tuple(tuple(m[j:j+1] for m in s) for s in v)
            d=dict(classes=previous.names,coordinate_version='aligned/S0Q0/'+sid+'/stack/originals117',
                   winner=previous.names[logits[0][j].argmax()])
            d.update({k:z[j] for k,z in zip(('scores','direct','raw','restored'),logits)})
            r=restored.predict_one(q[j],partial,d)
            np.testing.assert_allclose(r['scores'],all_scores['native_refresh'][j],atol=1.e-9)
            np.testing.assert_allclose(r['direct'],all_scores['native_direct'][j],atol=1.e-9)
            if j in result:
                assert np.array_equal(result[j],r['scores'])
            result[j]=r['scores']
        with pytest.raises(ValueError):
            restored.predict_one(q[0],partial,dict(d,coordinate_version='aligned/S0Q0/next/originals117'))
    with pytest.raises(ValueError):
        Registration.extend(first,['t'],['k'],np.array([6]),'bad',x,f)
    with pytest.raises(ValueError):
        Registration.extend(first,names[:5],first.ids[:25],np.repeat(np.arange(6,11),5),
                            'bad',x[:25],features(25))


def test_inference_view_must_not_share_enrolled_records(tmp_path):
    class Registered:
        ids=('held',)
    np.savez(tmp_path/'query.npz',ids=['held'],iq=np.zeros((1,2,256),'f'))
    with pytest.raises(ValueError,match='conflicting'):
        run.observations(tmp_path,dict(scope='open'),np.array(['held']),Registered())
