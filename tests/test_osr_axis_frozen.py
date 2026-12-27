import json
import numpy as np
import pytest

from experiments.osr import axis_frozen as frozen
from experiments.osr import axis_transfer as axis
from experiments.pamf_phase2_practical.milkr.source_bridge import DIMS
from experiments.pamf_phase2_practical.teacher_features import AdaptiveResidualBridge


def test_c8_only_matches_original_projection_and_refuses_wrong_roles(tmp_path):
    rng = np.random.default_rng(609)
    payload = {}
    for i, d in enumerate(DIMS):
        for key, shape in zip(frozen.CCA[i], [(2*d,), (2*d,), (2*d, 64), (2*d, 64)]):
            payload[key] = rng.normal(size=shape)
        for path in frozen.NET:
            for key, shape in zip(path[i], [(64, 2*d), (64,), (64, 64), (64,)]):
                payload[key] = rng.normal(size=shape).astype('f')
    params = tmp_path / 'c8.npz'
    basis = tmp_path / 'basis.npz'
    dest = tmp_path / 'deploy.npz'
    meta = tmp_path / 'frozen.json'
    np.savez(params, **payload, unused=np.arange(7))
    np.savez(basis, table=rng.normal(size=(4,139)))
    info = dict(model='axis_transfer', path='paired', target_reads=0, query_reads=1,
                parent='20261101-phase2-r42-mix16-mgpu-m4-r07', OE_rows=0)
    meta.write_text(json.dumps(info), encoding='utf8')
    with pytest.raises(ValueError):
        frozen.export(params, basis, dest)
    assert not dest.exists()
    info['query_reads'] = 0
    meta.write_text(json.dumps(info), encoding='utf8')
    frozen.export(params, basis, dest)
    with np.load(dest, allow_pickle=False) as f:
        assert 'unused' not in f.files
    deploy = frozen.Frozen(dest)
    original = AdaptiveResidualBridge([deploy.bridge, deploy.bridge])
    shapes = dict(zip((*frozen.BLOCKS[:5], 'sig_views'), (320, 192, 320, 320, 320, 672)))
    views = [{k: rng.normal(size=(2, d)) for k, d in shapes.items()} for _ in range(2)]

    def full(iq, restored):
        native = views[int(restored)]
        dual = dict(native, **{'C4_'+k: v for k, v in native.items()},
                    teacher_phase_logits=np.zeros((2,4,6)))
        return original.transform(dual, restored=restored), dual

    raw, restored = rng.normal(size=(2,2,2,256)).astype('f')
    expected = axis.extract(raw, restored, full)
    np.testing.assert_array_equal(deploy.features(raw, restored, *views), expected)
    with pytest.raises(ValueError):
        deploy.features(raw, restored, views[0], {k:v[:1] for k,v in views[1].items()})


def test_cached_reference_depends_only_on_current_enrollment():
    rng = np.random.default_rng(612)
    support = rng.normal(size=(8,5,55,320)).astype('f')
    table = rng.normal(size=(4,139))
    g = axis.AxisTransfer.register(support[:6], params={'table':table})
    for n in (6,8):
        if n == 8:
            g = axis.AxisTransfer.register(support[6:], previous=g)
        for _ in range(2):
            q = rng.normal(size=(1,55,320)).astype('f')
            fresh = g.apply_scores(g.predict(q, g.x, g.params))
            cached = g.scores(q)
            for a,b in zip(fresh,cached):
                np.testing.assert_allclose(a,b,atol=1e-10)
            assert g.reference_means.shape[0] == n
