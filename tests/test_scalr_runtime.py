import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import (
    scalr_live_run as job, scalr_shared_dispatch as dispatch, scalr_paired_handoff as api,
    scalr_single_packet as packet, scalr_verified_choice as choice)
from experiments.pamf_phase2_practical.milkr.scalr_prefix_evidence import decisions
from experiments.pamf_phase2_practical.milkr.scalr_subband import normalize


def test_wrong_frontend_and_mixed_registration_are_rejected():
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_live_handoff_20261230.json').read_text())
    job.check(c)
    for key in ('source','aligned','sessions','arms','backcheck','reference','units','seed','verifiers','recipe'):
        with pytest.raises(ValueError):
            job.check(dict(c,**{key:'different'}))
    damaged=copy.deepcopy(c)
    damaged['units'][0]['splits'][0]='different'
    with pytest.raises(ValueError):
        job.check(damaged)
    with pytest.raises(ValueError):
        api.prepare(object())


def test_cached_prefix_uses_the_correct_intersecting_packet_sets():
    rng=np.random.default_rng(13)
    mask=np.array([True,False,False,True])
    direct=np.array([False,True,False,True])
    bank=[[rng.normal(size=(4,n)) for n in (6,11,16)] for _ in range(2)]
    for length,idx in ((1,0),(-1,1)):
        paired,native=decisions(None,None,None,length,mask,direct,prefixes=bank)
        a,b=bank[0][idx],bank[1][idx]
        np.testing.assert_array_equal(np.where(mask,(normalize(a)+normalize(b)).argmax(1),-1),paired)
        np.testing.assert_array_equal(np.where(mask|direct,a.argmax(1),-1),native)


def test_cross_queue_capacity_counts_other_scalr_and_waiting_osr(tmp_path,monkeypatch):
    monkeypatch.setattr(dispatch,'devices',lambda:({2:('gpu',9000)},{('gpu',7):550}))
    (tmp_path/'SCALR.json').write_text(json.dumps(dict(owner='SCALR',
        reservations=[dict(gpu=2,pid=7,peak_mib=1250)])))
    (tmp_path/'SCALR-live.json').write_text(json.dumps(dict(owner='SCALR',
        reservations=[dict(gpu=2,pid=8,peak_mib=1600)])))
    (tmp_path/'OSR-case.json').write_text(json.dumps(dict(owner='OSR',ready=[1],peak_mib=2000)))
    assert dispatch.capacity(tmp_path,2,[],own_file='SCALR-live.json')==9000-700-2000
    assert dispatch.capacity(tmp_path,2,[])==9000-1600-2000


def test_real_time_columns_follow_the_public_nomination_rule():
    names=tuple('MNBVCXZASDF')
    rng=np.random.default_rng(1000)
    for _ in range(40):
        item=dict(classes=names,coordinate_version='aligned/S0Q0/s/live/originals117')
        for k in ('scores','direct','raw','prefix_scores','prefix_direct','guarded_scores'):
            item[k]=rng.normal(size=len(names))
        z=rng.normal(size=len(names))
        output=packet.nominations(item,z,names,'s')
        live=choice.confirmed_handoff(item,z,classes=names,split_id='s')
        j,s=output['hold_consensus']
        assert tuple(output)==packet.POLICIES
        assert live['candidate']==names[j] and live['membership_score']==s==output['raw'][1]
        assert s<0 or z[j]>=0
        assert output['route_strict'][1]<=output['route_selective'][1]


def test_old_predictions_are_not_read_before_blind_freeze(tmp_path):
    from experiments.pamf_phase2_practical.scalr_handoff_score import compare_offline
    (tmp_path/'predictions_complete.json').write_text('{"status":"RUNNING"}')
    with pytest.raises(ValueError):
        compare_offline({},tmp_path)


def test_cached_registration_preserves_packet_evidence_without_updating_support():
    from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import fit_block
    from tests.test_milkr_adaptive_residual import example,fixed
    rng=np.random.default_rng(2301)
    names=tuple(f'device-{j}' for j in range(11))
    ids=np.asarray([f'fixed-{k}' for k in range(55)])
    iq=rng.normal(size=(58,2,256))
    features=[dict(example(seed,58),observed_iq=iq) for seed in (77,103)]
    def take(start,end):
        return [{k:v[start:end] for k,v in f.items()} for f in features]
    previous=None
    for lo,hi in [(0,6),(6,11)]:
        ix=slice(5*lo,5*hi)
        previous=fit_block(previous,names[lo:hi],np.arange(55)[ix]//5,ids[ix],take(5*lo,5*hi),
                           dict(fixed(),ridge=.001),'t'+str(hi))
        model=api.Originals.fit(previous)
        ordinary=api.prepare(model)
        fast=api.prepare(model,cached=True)
        assert fast.projections.nbytes>0
        results=[]
        for k in [55,56,57,55]:
            inputs=take(k,k+1)
            result=api.candidates(fast,*inputs)
            reference=api.candidates(ordinary,*inputs)
            assert job.compare_outputs(reference,result)<1.e-7
            results.append(result)
        assert job.compare_outputs(results[0],results[-1])==0
        with pytest.raises(ValueError):
            api.candidates(fast,*take(55,57))
    previous.pair.raw.policies[-1].models[0].vectors[0,0,0]+=1
    with pytest.raises(ValueError,match='support columns'):
        api.prepare(model,cached=True)


def test_cache_keeps_the_exact_reference_and_uses_lexical_ties_in_separation():
    from experiments.pamf_phase2_practical.scalr_handoff_score import separation_scores
    root=Path(__file__).parents[1]
    cfg=json.loads((root/'configs/pamf_phase2_scalr_cached_handoff_20261230.json').read_text())
    job.check(cfg)
    for k in ('backcheck','units','verifiers','alignment','arms','source','gate'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{k:'wrong'}))
    z=np.zeros((4,7))
    z[0,0]=z[0,1]=2
    z[1,6]=5
    z[2,2]=3
    z[3,5]=1
    names=np.array(list('BACDEFG'))
    y=np.array([0,6,6,12])
    p=np.array([1,6,2,5])
    table={r['group']:r for r in separation_scores(y,names,{'raw':z},{'raw':p})}
    assert table['old']['top2']==1 and table['old']['same_group_error']==1
    assert table['new']['cross_error']==1 and table['new']['top1']==1
    assert table['known']['top1']==1 and table['unknown']['top1'] is None
    with pytest.raises(ValueError):
        list(separation_scores(y,names,{'raw':z},{'raw':z.argmax(1)}))


def test_phase_batch_rejects_extra_packets_and_mixed_sources(monkeypatch):
    from types import SimpleNamespace
    import sys
    from experiments.pamf_phase2_practical import scalr_packed_pair as packed
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_phase_batch_20261230.json').read_text())
    job.check(cfg)
    for key in ('aligned','recipe','backcheck','source','units','verifiers','gate'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:'other'}))
    monkeypatch.setitem(sys.modules,'experiments.osr',SimpleNamespace(six_response=None))
    iq=np.ones((1,2,256),dtype=np.float32)
    with pytest.raises(ValueError,match='single paired'):
        packed.paired_readout(None,np.repeat(iq,2,axis=0),iq)
    with pytest.raises(ValueError,match='single paired'):
        packed.paired_readout(None,iq,iq.astype(float))
    probe=packed.PhaseFrontend(None,None,None,None)
    with pytest.raises(ValueError,match='one aligned'):
        probe.extract(iq)


def test_packed_views_preserve_route_order_and_four_phase_logits(monkeypatch):
    from types import SimpleNamespace
    import sys
    import torch
    from experiments.pamf_phase2_practical import scalr_packed_pair as packed
    x=torch.nn.Identity()
    y=torch.nn.Identity()
    reader=SimpleNamespace(core=SimpleNamespace(id_backbone=SimpleNamespace(t1=x,pa_b2=y)))
    calls=[]
    def capture(_,v):
        calls.append(tuple(v.shape))
        signal=x(v[:,0,:1])
        recovered=y(v[:,1,:1])
        return {'test':signal},torch.cat((signal,recovered),dim=1)
    hooks=SimpleNamespace(patch=SimpleNamespace(combined=lambda a,b:torch.cat((a,b,a,b),dim=1)),
                          reduce_views=lambda v:v.mean(0),branch=SimpleNamespace(WIDTH=1),WIDTH=1)
    monkeypatch.setitem(sys.modules,'experiments.osr',SimpleNamespace(six_response=hooks))
    monkeypatch.setattr(packed.phase_orbit,'capture',capture)
    monkeypatch.setattr(packed.phase_orbit,'ensemble_moments',
                        lambda f:dict(test=np.stack([g['test'] for g in f],axis=1)))
    iq=np.random.default_rng(52).normal(size=(2,2,256)).astype('f')
    out=packed.paired_readout(reader,iq[:1],iq[1:],'cpu')
    assert calls==[(16,2,256)]
    assert not x._forward_hooks and not y._forward_hooks
    for j,(view,extra) in enumerate(out):
        phases=np.stack([packed.phase_orbit.rotate_eighth(iq[j:j+1],k) for k in range(8)],axis=1)
        np.testing.assert_array_equal(view['test'],phases[:,:,0,:1])
        np.testing.assert_array_equal(view['teacher_phase_logits'],phases[:,::2,:,0])
        assert extra.shape==(1,4)
