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
