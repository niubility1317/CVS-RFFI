from pathlib import Path
import copy
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_handoff_panel as panel
from experiments.pamf_phase2_practical import scalr_robust_handoff as robust
from experiments.pamf_phase2_practical.scalr_handoff_score import score


def test_exact_roster_and_freeze(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_robust_handoff_20261230.json').read_text())
    panel.check(cfg)
    for section in ('arm','space','run_id'):
        changed=copy.deepcopy(cfg)
        changed['verifiers']['R243'][section]='other'
        with pytest.raises(ValueError):
            panel.check(changed)
    with pytest.raises(ValueError):
        panel.check(dict(cfg,units=[]))
    (tmp_path/'predictions_complete.json').write_text('{"status":"NOT_FIXED"}')
    with pytest.raises(ValueError,match='Incomplete handoff'):
        score(cfg,tmp_path)


def test_both_paths_must_improve_and_neutral_ties_keep_original():
    # The best common correction can be second in both branches.
    labels=('B','D','A','C')
    a=np.array([[3,6,5,1],[3,6,2,1],[3,3,3,3],[1,4,4,0]],float)
    b=np.array([[3,1,5,6],[3,2,6,1],[3,3,3,4],[1,4,4,0]],float)
    raw=np.zeros(4,int)
    initial=robust.propose(labels,raw,a,b)
    np.testing.assert_array_equal(initial['dominant'],[2,0,0,2])
    again=robust.propose(labels,raw,a*5.-1.,b*.1+10.)
    np.testing.assert_array_equal(initial['dominant'],again['dominant'])
    for i in range(len(a)):
        check=robust.propose(labels,raw[i:i+1],a[i:i+1],b[i:i+1])
        for k in initial:
            assert check[k][0]==initial[k][i]


def test_frozen_reference_and_per_name_acceptance_with_independent_packets():
    rng=np.random.default_rng(138)
    labels=tuple('ABCDEFGHIJK')
    a,b,table=rng.normal(size=(3,41,11))
    named={k:rng.integers(0,11,len(a)) for k in (*panel.NOMINATIONS,*panel.MORE,*panel.LATEST)}
    named.update(orig_direct=a.argmax(1),originals=b.argmax(1))
    routes=panel.policies(named,table,table,table)
    v=robust.policies(labels,named,a,b,table,routes)
    assert list(v)==list(robust.ARMS)
    for i,values in enumerate(table):
        item=dict(classes=labels,coordinate_version='aligned/S0Q0/test/path/originals117',scores=b[i],direct=a[i])
        for field,arm in [('raw','raw'),('prefix_scores','prefix_evidence'),('prefix_direct','pe_direct'),
                          ('guarded_scores','guarded')]:
            item[field]=np.eye(11)[named[arm][i]]
        for key in (*robust.HOLD,'strict_dominant'):
            r=robust.handoff(item,values,classes=labels,split_id='test',policy=key)
            assert r['candidate']==labels[v[key][0][i]]
            assert r['membership_score']==v[key][1][i]
            if key in robust.HOLD:
                assert r['membership_score']==values[named['raw'][i]]
            if r['accepted']:
                assert r['identity_score']>=0 and values[named['raw'][i]]>=0
            else:
                assert r['identity'] is None
        with pytest.raises(ValueError):
            robust.handoff(item,values,classes=labels,split_id='future')
