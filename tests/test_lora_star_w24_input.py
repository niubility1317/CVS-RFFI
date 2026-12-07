import importlib.util
from pathlib import PurePosixPath

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main.clean_aperture import ALL_CHIRPS, clean_iq


def adapter():
    name = 'experiments.pamf_lora_main.star_b_w24_input'
    spec = importlib.util.find_spec(name)
    assert spec is not None, 'The STAR B W24 input adapter is missing'
    return __import__(name, fromlist=['*'])


def test_w24_input_matches_pamf_for_every_chirp_and_edge():
    rng = np.random.default_rng(9)
    raw = (rng.standard_normal((3, 8192)) + 1j*rng.standard_normal((3, 8192))).astype(np.complex64)
    pamf = clean_iq(raw, 384, ALL_CHIRPS, native_edges=True, edge_points=24)
    actual = adapter().iq_tensor(raw, 'star_b', 'cpu').numpy()
    assert actual.shape == (3, 2, 3456)
    np.testing.assert_array_equal(actual.reshape(3, 2, 8, 432).transpose(0, 2, 1, 3), pamf)


def test_precomputed_w24_input_preserves_values_without_renormalization():
    pamf = np.arange(2*8*2*432, dtype=np.float32).reshape(2, 8, 2, 432) / 13
    actual = adapter().iq_tensor(pamf, 'star_b', 'cpu').numpy()
    np.testing.assert_array_equal(actual.reshape(2, 2, 8, 432).transpose(0, 2, 1, 3), pamf)


def test_star_encoding_retains_w24_samples_and_own_fft_slots():
    x = torch.arange(2*2*3456, dtype=torch.float32).reshape(2, 2, 3456) / 1000
    output = adapter().star_encode_iq(x)
    assert output.shape == (2, 2, 27648)
    torch.testing.assert_close(output[:, :, :3456], x)
    assert torch.count_nonzero(output[:, :, 3456:13824]) == 0
    z = torch.complex(x[:, 0], x[:, 1])
    expected = torch.fft.fft(torch.nn.functional.pad(z, (0, 3456)), norm='ortho')
    torch.testing.assert_close(torch.complex(output[:, 0, 13824:20736], output[:, 1, 13824:20736]), expected)
    assert torch.count_nonzero(output[:, :, 20736:]) == 0


@pytest.mark.parametrize('shape', [(2, 2, 8192), (2, 7, 2, 432), (2, 8, 2, 408)])
def test_rejects_incompatible_or_incomplete_w24_input(shape):
    with pytest.raises(ValueError):
        adapter().iq_tensor(np.ones(shape, dtype=np.float32), 'star_b', 'cpu')


def test_training_config_keeps_target_and_truth_out():
    m = adapter()
    from experiments.pamf_lora_main.ra_author_pl import validate_train_config
    runtime = {k: '/tmp/' + k for k in ('run_id','run_root','code_commit','source_root',
        'satellite_root','u_satellite_root','ibrff_model_root','sdg_model_root','target_root','project')}
    config = m.job_config(runtime, 'train')
    validate_train_config(config)
    assert 'target_root' not in config
    assert config['star_pseudo_threshold'] == .95
    assert config['input_samples'] == 3456
    assert config['star_encoding_samples'] == 27648
    assert config['w24_input_shape'] == [8, 2, 432]
    assert m.job_config(runtime, 'predict')['target_root'] == runtime['target_root']
    with pytest.raises(ValueError):
        validate_train_config({**config, 'target_root': '/forbidden'})


def test_source_cache_uses_w24_values_and_hides_unlabeled_tx(tmp_path, monkeypatch):
    import json
    m = adapter()
    cache, sat = tmp_path/'clean', tmp_path/'sat'
    cache.mkdir(); sat.mkdir()
    (cache/'complete.json').write_text(json.dumps({
        'status':'CLEAN_SOURCE_READY', 'samples':384, 'source_protocol':'lora_full_packets_v1',
        'chirps':list(ALL_CHIRPS), 'native_edge_positions':list(range(24))+list(range(1000, 1024))
    }), encoding='utf-8')
    (sat/'satellite_source.json').write_text(json.dumps({
        'status':'SOURCE_READY', 'role':'L_s', 'count':2, 'draws':2,
        'seed':2026112548, 'target_reads':0
    }), encoding='utf-8')
    data = {}
    for role, n in [('L_s',2),('U_s',3),('V',4)]:
        np.save(cache/(role+'.npy'), np.full((n,8,2,432), n, dtype=np.float32))
        data[role] = (np.zeros((n,8192), dtype=np.complex64),
                      None if role == 'U_s' else np.arange(n), np.zeros(n, dtype=np.int64))
    np.save(sat/'L_s_satellite.npy', np.full((2,2,8,2,432), 7, dtype=np.float32))
    monkeypatch.setattr(m, '_ORIGINAL_SOURCE', lambda config: (data.copy(), None))
    cfg = {'w24_source_cache':str(cache), 'w24_l_satellite_root':str(sat)}
    loaded, augmented = m.w24_source(cfg)
    assert loaded['U_s'][1] is None
    assert loaded['U_s'][0].shape == (3,8,2,432)
    assert np.all(loaded['L_s'][0] == 2) and np.all(augmented == 7)
    data['U_s'] = (data['U_s'][0], np.zeros(3), data['U_s'][2])
    with pytest.raises(ValueError, match='hidden'):
        m.w24_source(cfg)


def test_adapter_works_when_numpy_torch_direct_bridge_is_unavailable(monkeypatch):
    def broken_bridge(*args, **kwargs):
        raise TypeError('NumPy ABI bridge unavailable')
    monkeypatch.setattr(torch, 'from_numpy', broken_bridge)
    w24 = np.ones((2, 8, 2, 432), dtype=np.float32)
    out = adapter().iq_tensor(w24, 'star_b', 'cpu')
    assert out.shape == (2, 2, 3456)
    assert torch.all(out == 1)
