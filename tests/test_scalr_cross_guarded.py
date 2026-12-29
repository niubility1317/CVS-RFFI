import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from experiments.pamf_phase2_practical import scalr_cross_guarded as job
from experiments.pamf_phase2_practical.milkr.scalr_corroboration import guarded, rerank


def test_wrong_receiver_or_scope_fails():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_cross_guarded_20261230.json').read_text())
    job.check(cfg)
    for key in ('seed','units','reference','gate','alignment','aligned','arms','primary'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:'other'}))


def test_replay_matches_dense_for_both_paths_and_keeps_incumbent(monkeypatch):
    rng=np.random.default_rng(917)
    size=16
    names=[f'T{i:02d}' for i in range(size)][::-1]
    prev=SimpleNamespace(cut=11,pair=SimpleNamespace(raw=SimpleNamespace(methods=[SimpleNamespace(y=[])])))
    obj=SimpleNamespace(previous=prev,support=None)
    left,right=[rng.normal(size=(90,size)) for _ in range(2)]
    left[0,:] = -2.
    left[0,7],left[0,13] = 2.,1.99
    local,joint,single=[rng.random(left.shape) for _ in range(3)]
    local[::2,13]=joint[::2,13]=4.
    local[1::4,6]=single[1::4,6]=4.
    # One row has a tied historical/arrival pair; another has a tied old/new maximum.
    left[2,7]=left[2,13]=4.
    left[4,1]=left[4,10]=4.
    payload=dict(row=np.arange(len(left)))
    monkeypatch.setattr(job,'witnesses',lambda *_:(local,joint,single))
    monkeypatch.setattr(job,'parent_scores',lambda o,a,b:(left[a['row']],right[a['row']]))
    def pack(d):
        out={}
        for k,v in d.items():
            out[k],out['old_'+k]=job._decisions(v,names)
            out['new_'+k]=job._decisions(v[:,6:],names[6:])[0]+6
        return out
    prior=pack(dict(memory=left,mem_direct=right))
    expected=pack(dict(guarded=guarded(left,local,joint,11),
                       guard_direct=guarded(right,local,single,11),
                       guard_free=rerank(left,local,joint,scale=.5)))
    out,used=job.replay(obj,payload,payload,prior,names)
    assert 0<used<len(left) and out['guarded'][0]==7 and out['guard_free'][0]==13
    assert set(out)==set(expected)
    for key in expected:
        np.testing.assert_array_equal(out[key],expected[key])
    prior['memory'][0]=3
    with pytest.raises(ValueError):
        job.replay(obj,payload,payload,prior,names)


def test_background_reference_and_nested_donor_outputs(monkeypatch):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_cross_background_20261230.json').read_text())
    job.check(cfg)
    for key in ('reference','seed','gate','primary','units','arms'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:'wrong'}))
    names=list('ABCDEFGHIJK')
    left=np.eye(11)
    right=left[::-1].copy()
    prior={}
    for key,val in [('memory',left),('mem_direct',right)]:
        prior[key],prior['old_'+key]=job._decisions(val,names)
        prior['new_'+key]=job._decisions(val[:,6:],names[6:])[0]+6
    monkeypatch.setattr(job,'parent_scores',lambda *_:(left,right))
    def evaluate(*args):
        scores={k:right if k in ('bg_direct','guard_direct') else left for k in (*job.EXTRA,*job.MORE)}
        for key in ('before0','before1','after0','after1'):
            scores[key]=scores.pop('bg_'+key)
        scores['before0']=right
        return scores,dict(subband_z=left,paired_z=left,direct_z=right)
    obj=SimpleNamespace(previous=None,evaluate=evaluate)
    out,n=job.replay_background(obj,{}, {},prior,names)
    assert n==len(names) and 'before0' not in out
    np.testing.assert_array_equal(out['bg_before0'],prior['mem_direct'])
    np.testing.assert_array_equal(out['bg_after0'],prior['memory'])
    prior['old_memory'][1]=2
    with pytest.raises(ValueError):
        job.replay_background(obj,{}, {},prior,names)


def test_spectral_transfer_needs_the_identical_record_source():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_cross_spectral_20261230.json').read_text())
    job.check(cfg)
    for key in ('reference','scores_from','units','alignment','gate','arms'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:'other'}))


def test_only_disputed_current_packets_need_features_and_frozen_source(monkeypatch):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_cross_prefix_20261230.json').read_text())
    job.check(cfg)
    for k in ('scores_from','prefix_source','reference','arms','units'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{k:'other'}))
    base=np.zeros((4,16))
    base[:,2]=1.
    base[:,12]=2.
    base[0,2]=1.9
    base[1,7]=1.8
    base[2,5]=3.
    iq=np.arange(4)
    matched=np.zeros((4,16))
    matched[0,2]=1.
    z=np.zeros_like(matched)
    z[1,7]=2.
    ref=dict(s_spectral_domain=base,s_sd_direct=base,paired_z=z,whitened_z=z,direct_z=z)
    model=SimpleNamespace(support=(None,),previous=SimpleNamespace(cut=11,pair=None))
    monkeypatch.setattr(job,'project',lambda iq:iq)
    monkeypatch.setattr(job,'gram',lambda x,r:[matched[x]])
    def decide(pair,a,b,length,q,t):
        v=np.full(len(a),-1,int)
        v[q]=2 if length==1 else 7
        return v,v
    monkeypatch.setattr(job,'decisions',decide)
    received=[]
    def load(items):
        received.extend(items.tolist())
        return items,items
    preds,first,last,count=job.sparse_review(model,iq,ref,load)
    assert received==[0,1] and count==2
    np.testing.assert_array_equal(preds['prefix_evidence'].argmax(1),[2,7,5,12])
    np.testing.assert_array_equal(first,[2,-1,-1,-1])
    np.testing.assert_array_equal(last,[-1,7,-1,-1])


def test_original_corrections_keep_every_new_winner_and_exact_source():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_cross_originals_20261230.json').read_text())
    job.check(cfg)
    for key in ('original_source','prefix_source','reference','units','alignment','arms','gate'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:'other'}))
    z=dict(prefix_evidence=np.array([1,7,6]),originals=np.array([2,3,6]),
           new_prefix_evidence=np.array([6,7,6]),new_originals=np.array([6,7,6]))
    job.check_originals(z,'originals',5)
    for value in ([6,3,6],[2,3,8],[-1,3,6]):
        with pytest.raises(ValueError):
            job.check_originals(dict(z,originals=np.array(value)),'originals',5)
    with pytest.raises(ValueError):
        job.check_originals(dict(z,new_originals=np.array([8,7,6])),'originals',5)
