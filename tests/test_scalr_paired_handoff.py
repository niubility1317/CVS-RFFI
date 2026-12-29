import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_paired_handoff as api
from experiments.pamf_phase2_practical.scalr_registration import Registration
from tests.test_milkr_adaptive_residual import example, fixed


def test_read_only_prefix_and_single_packet(tmp_path):
    rng = np.random.default_rng(51)
    classes = [f"device-{j}" for j in range(11)]
    iq = rng.normal(size=(55, 2, 256))
    views = [dict(example(seed, 55), observed_iq=iq) for seed in (1, 2)]
    def sample(fr, to):
        return [{k:v[fr:to] for k,v in f.items()} for f in views]
    y = np.arange(55)//5
    ids = np.arange(55).astype(str)
    left, right = [Registration.start(classes[:6], feat, y[:30], ids[:30], readout='neighbor',
                    fixed=dict(fixed(), ridge=.001), path=path, version=f'aligned/{path}/B')
                    for feat, path in zip(sample(0, 30), ('S0Q0', 'PGT2_F'), strict=True)]
    base = api.Dual.fit(left, right, False)
    base.save(tmp_path, 0)
    old = api.Continuity.fit(api.Steering.fit(api.Transfer.fit(base, False)))
    state = old.append(classes[6:], *sample(30, 55), y[30:], ids[30:], 'C')
    state.previous.parent.base.save(tmp_path, 5)
    state.previous.parent.save(tmp_path/'metric-5.npz')
    state.previous.save(tmp_path/'steer-5.npz')
    state.save(tmp_path/'continuity-5.npz')
    with pytest.raises(ValueError, match='Wrong registration'):
        api.load(tmp_path, tmp_path, n=5, split_id='D')
    with pytest.raises(ValueError, match='Incomplete'):
        api.load(tmp_path, tmp_path, n=5, split_id='C', continuity_dir=tmp_path)
    left, right = sample(0, 1)
    with pytest.raises(ValueError, match='same received'):
        api.candidates(state, left, dict(right, observed_iq=iq[1:2]))
    with pytest.raises(ValueError, match='one'):
        api.candidates(state, *sample(0, 2))
    original = api.candidates(old, left, right)
    assert original['arrival_gap'] is None and original['group_gap'] is None
    for expected, dirs in ((state.previous.parent, {}), (state.previous, dict(steering_dir=tmp_path)),
                           (state, dict(steering_dir=tmp_path, continuity_dir=tmp_path))):
        restored = api.load(tmp_path, tmp_path, n=5, split_id='C', **dirs)
        obj = api.candidates(restored, left, right)
        before = expected.predict_one(left, right)
        np.testing.assert_allclose(obj['scores'], before['scores'], atol=1.e-7)
        np.testing.assert_allclose(obj['local_distances'], before['distances'], atol=1.e-7)
        assert obj['winner'] == classes[obj['candidate_order'][0]]
        assert obj['arrival_gap'] == obj['group_gap'] and obj['arrival_start'] == 6
        assert obj['raw_winner'] == classes[before['raw'].argmax()]
        assert not obj['rejection_enabled']


def test_single_verified_nomination_matches_frozen_table():
    from experiments.pamf_phase2_practical.scalr_continuity_run import bind_pair
    result = dict(raw_winner='C',winner='A',classes=('C','A','B'),
                  coordinate_version='aligned/S0Q0/trainV/continuity101/trust102')
    scores = np.array([[0.,.6,-1.],[.2,-.1,1.],[-.2,.1,.5],[-.8,-.3,1.]])
    names,gate = bind_pair(scores[:,0],scores[:,1],np.zeros(4,int),np.ones(4,int))['verified_switch']
    keys = dict(classes=result['classes'],split_id='trainV')
    for i,v in enumerate(scores):
        a = api.verified_nomination(result,v,**keys,retain_membership=True)
        assert a['membership_score']==gate[i] and a['accepted']==(gate[i]>=0)
        assert a['identity']==(result['classes'][names[i]] if gate[i]>=0 else None)
        assert not a['accepted'] or a['identity_score']>=0
        b = api.verified_nomination(result,v,**keys)
        assert b['accepted']==(v[1]>=0)
        assert b['identity']==('A' if v[1]>=0 else None)
        joint = api.verified_nomination(result,v,**keys,both_required=True)
        assert joint['membership_score']==min(v[:2]) and joint['policy']=='both_required'
        assert joint['identity']==('A' if min(v[:2])>=0 else None)
    with pytest.raises(ValueError):
        api.verified_nomination(result,scores[0],**keys,retain_membership=True,both_required=True)
    for bad in [dict(keys,classes=('A','B','C')),dict(keys,split_id='train')]:
        with pytest.raises(ValueError):
            api.verified_nomination(result,scores[0],**bad)
    with pytest.raises(ValueError):
        api.verified_nomination(result,scores,**keys)
