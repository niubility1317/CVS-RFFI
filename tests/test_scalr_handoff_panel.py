import copy
import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_handoff_panel as panel
from experiments.pamf_phase2_practical.scalr_verified_choice import choose,handoff


def test_verified_switch_preserves_acceptance_at_all_thresholds():
    support=np.array([[0,1,0],[0,1,0],[0,0,1],[0,0,1],[0,1,0]])
    joint=support.copy()
    joint[2]=[0,1,0]
    scores=np.array([[0,1,.1], [.8,.4,.1],[-.2,.4,.1],[.1,.3,.1],[.5,.5,.1]])
    prior,novel=np.zeros(5,int),np.ones(5,int)
    name,member=choose(prior,novel,support,joint,scores)
    assert name.tolist()==[1,0,1,0,0]
    assert choose(prior,novel,support,joint,scores,mode='both')[0].tolist()==[1,0,0,0,0]
    for t in (-2.,-.1,0.,.1,.5,.8,1.):
        assert np.array_equal(member>=t,scores[:,0]>=t)
        assert np.all(scores[np.arange(5),name][member>=t]>=t)
    template=dict(coordinate_version='aligned/S0Q0/trainV/guarded107/background109',
                  classes=['X','Q','Z'],guarded_scores=[.6,.1,.2],scores=[.1,.7,.6])
    for i in range(len(scores)):
        decision=dict(template,subband_z=support[i],paired_z=joint[i])
        actual=handoff(decision,scores[i],classes=template['classes'],split_id='trainV')
        assert actual['candidate']==template['classes'][name[i]]
        assert actual['accepted']==(member[i]>=0)
        assert not actual['accepted'] or actual['identity_score']>=actual['membership_score']
    with pytest.raises(ValueError):
        handoff(decision,scores[0],classes=template['classes'],split_id='other')
    with pytest.raises(ValueError):
        choose(prior,novel,support,joint,scores*float('nan'))


def test_bind_exact_field_per_name_and_order():
    ids=np.array(['p1','p2'])
    names=np.array(['T1','T2','T3'])
    f=dict(ids=ids,names=names,split='s',arms=['different','fixed'],space='version',
           scores=np.arange(12).reshape(2,3,2))
    def read(v):
        return panel.matrix(v,names,ids,'s','fixed','version')
    np.testing.assert_array_equal(read(f),f['scores'][:,:,1])
    for key,val in [('space','other'),('ids',ids[::-1]),('names',names[::-1]),
                    ('split','other'),('arms',['fixed','fixed'])]:
        with pytest.raises(ValueError):
            read(dict(f,**{key:val}))


def test_only_declared_pagr_verifiers_and_one_exact_roster():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_handoff_panel_20261230.json').read_text())
    panel.check(cfg)
    for key in ('arm','space','run_id'):
        other=copy.deepcopy(cfg)
        other['verifiers']['R214'][key]='other'
        with pytest.raises(ValueError):
            panel.check(other)
    with pytest.raises(ValueError):
        panel.check(dict(cfg,units=[]))


def test_intersection_and_authorized_switch_have_no_new_accepts():
    rng=np.random.default_rng(271)
    named={k:rng.integers(0,11,72) for k in panel.NOMINATIONS}
    a,b,t=rng.normal(size=(3,72,11))
    result=panel.policies(named,a,b,t)
    assert list(result)==list(panel.POLICIES)
    for arm in ('guarded_background','choose_score','choose_both','choose_either','strict_choice'):
        assert np.all(result[arm][1]<=result['guarded'][1])
    for arm in ('raw_guarded','raw_background','strict_choice'):
        assert np.all(result[arm][1]<=result['raw'][1])


def test_route_agreement_deployed_packet_and_role_safety():
    from experiments.pamf_phase2_practical.scalr_verified_choice import route_handoff
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_route_agreement_20261230.json').read_text())
    panel.check(cfg)
    for key in ('solver','source','arms','units','primary'):
        with pytest.raises(ValueError):
            panel.check(dict(cfg,**{key:'other'}))
    rng=np.random.default_rng(833)
    table=rng.normal(size=(17,6))
    nominees={k:rng.integers(0,6,len(table)) for k in (*panel.NOMINATIONS,*panel.MORE)}
    nominees['pe_direct'][::2]=nominees['prefix_evidence'][::2]
    view=panel.policies(nominees,table,table,table)
    assert tuple(view)==panel.ROUTES
    titles=('F','E','A','B','C','D')
    for i,v in enumerate(table):
        decision=dict(classes=titles,coordinate_version='aligned/S0Q0/episode/something/prefix114')
        for key,arm in [('scores','prefix_evidence'),('guarded_scores','guarded'),('direct','pe_direct'),('raw','raw')]:
            decision[key]=np.eye(6)[nominees[arm][i]]
        for mode in ('route_agreement','route_selective','route_strict','route_held'):
            r=route_handoff(decision,v,classes=titles,split_id='episode',policy=mode)
            name,member=view[mode]
            assert r['candidate']==titles[name[i]] and r['accepted']==(member[i]>=0)
            assert r['identity_score']>=r['membership_score']
            assert r['identity']==(titles[name[i]] if member[i]>=0 else None)
        with pytest.raises(ValueError):
            route_handoff(decision,v,classes=titles,split_id='other')
    assert np.all(view['route_strict'][1]<=view['raw'][1])
    assert np.all(view['route_strict'][1]<=view['route_selective'][1])
    np.testing.assert_array_equal(view['route_held'][1],view['guarded'][1])


def test_roster_replay_holds_membership_and_exact_single_packet():
    from experiments.pamf_phase2_practical.scalr_verified_choice import roster_handoff,ROSTER_ANCHORS
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_verified_roster_20261230.json').read_text())
    panel.check(cfg)
    for key in ('solver','source','arms','units','primary'):
        with pytest.raises(ValueError):
            panel.check(dict(cfg,**{key:'other'}))
    rng=np.random.default_rng(2604)
    table=rng.normal(size=(21,11))
    table[0]=1.
    table[1]=-1.
    nominees={k:rng.integers(0,11,len(table)) for k in (*panel.NOMINATIONS,*panel.MORE,*panel.LATEST)}
    nominees['pe_direct'][::2]=nominees['prefix_evidence'][::2]
    view=panel.policies(nominees,table,table,table)
    assert list(view)==cfg['arms']
    labels=tuple('KJIHGFEDCBA')
    for key,base in ROSTER_ANCHORS.items():
        who,member=view[key]
        np.testing.assert_array_equal(member,view[base][1])
        assert np.all(table[np.arange(len(table)),who]>=table[np.arange(len(table)),view[base][0]])
        np.testing.assert_array_equal(who[:2],view[base][0][:2])
        for i,v in enumerate(table):
            obj=dict(classes=labels,coordinate_version='aligned/S0Q0/trial/path/originals117')
            for slot,arm in [('scores','originals'),('direct','orig_direct'),('raw','raw'),
                             ('prefix_scores','prefix_evidence'),('prefix_direct','pe_direct'),
                             ('guarded_scores','guarded')]:
                obj[slot]=np.eye(11)[nominees[arm][i]]
            r=roster_handoff(obj,v,classes=labels,split_id='trial',policy=key)
            assert r['candidate']==labels[who[i]] and r['membership_score']==member[i]
            assert r['identity']==(labels[who[i]] if member[i]>=0 else None)
            assert r['identity_score']>=r['membership_score']
    with pytest.raises(ValueError):
        roster_handoff(obj,table[-1],classes=labels,split_id='mismatch')
    with pytest.raises(ValueError):
        roster_handoff(obj,table[-1],classes=labels[::-1],split_id='trial')


def test_switching_curve_including_ties_matches_every_threshold():
    from experiments.pamf_phase2_practical.scalr_handoff_score import switching_curve
    from experiments.pamf_phase2_practical.scalr_dual_score import weights
    y=np.array([0,0,1,1,1,2,2,3])
    raw=np.array([1,0,1,0,1,0,1,0])
    proposal=np.array([0,1,0,1,1,1,0,0])
    s=np.array([2,1,3,2,2,2,1,-1.])
    t=np.array([1,0,-1,2,1,0,2,-2.])
    x=switching_curve(y,2,raw,proposal,s,t)
    k,u=weights(y,y<2),weights(y,y>=2)
    points=[]
    for h in [np.inf,*sorted(set(s)|set(t),reverse=True)]:
        allow=s>=h
        winner=np.where(allow&(t>=h),proposal,raw)
        points.append([u@allow,k@(allow&(winner==y)),k@allow])
    far,good,accepted=np.asarray(points).T
    actual=100*np.diff(far)@((good[:-1]+good[1:])/2)
    assert x['OSCR']==pytest.approx(actual)
    assert x['A_at10']==pytest.approx(100*max(good[far<=.1]))
    assert x['max_R']==pytest.approx(100*(1-min(far[(accepted>=.9)&(good>=good[-1]-.02)])))


def test_confirmed_handoff_exact_anchor_and_same_packet():
    from experiments.pamf_phase2_practical.scalr_verified_choice import (
        CONDITIONAL,confirmed_handoff,verified_routes)
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_confirmed_handoff_20261230.json').read_text())
    panel.check(cfg)
    for field in ('space','arm','run_id'):
        changed=copy.deepcopy(cfg)
        changed['verifiers']['R224'][field]='mismatch'
        with pytest.raises(ValueError):
            panel.check(changed)
    rng=np.random.default_rng(119)
    table=rng.normal(size=(24,11))
    table[0]=1.
    nominees={k:rng.integers(0,11,len(table)) for k in (*panel.NOMINATIONS,*panel.MORE,*panel.LATEST)}
    nominees['orig_direct'][1::2]=nominees['originals'][1::2]
    nominees['pe_direct'][::2]=nominees['prefix_evidence'][::2]
    view=panel.policies(nominees,table,table,table)
    view.update(verified_routes(nominees,table,view))
    assert list(view)==cfg['arms']
    titles=tuple('ABCDEFGHIJK')
    for i,v in enumerate(table):
        item=dict(classes=titles,coordinate_version='aligned/S0Q0/test/path/originals117')
        for slot,arm in [('scores','originals'),('direct','orig_direct'),('raw','raw'),
                         ('prefix_scores','prefix_evidence'),('prefix_direct','pe_direct'),
                         ('guarded_scores','guarded')]:
            item[slot]=np.eye(11)[nominees[arm][i]]
        for arm,(origin,proposal) in CONDITIONAL.items():
            a=confirmed_handoff(item,v,classes=titles,split_id='test',policy=arm)
            prior,s=view[origin]
            new,t=view[proposal]
            assert a['reference']==titles[prior[i]] and a['proposed']==titles[new[i]]
            assert a['membership_score']==s[i]
            assert a['identity']==(None if s[i]<0 else titles[new[i] if t[i]>=0 else prior[i]])
            assert a['candidate']==titles[view[arm][0][i]]
            if a['accepted']:
                assert a['identity_score']>=0
