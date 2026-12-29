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
