import importlib
import importlib.util

import numpy as np
import pytest
import torch
from scipy import signal


def module():
    name = 'experiments.pamf_lora_main.ra_author_pl'
    assert importlib.util.find_spec(name) is not None, 'The LoRa author-method adapter is missing'
    return importlib.import_module(name)


def test_channel_independent_spectrogram_matches_author_formula():
    adapter = module()
    rng = np.random.default_rng(14)
    raw = (rng.standard_normal((2, 8192)) + 1j * rng.standard_normal((2, 8192))).astype(np.complex64)
    output = adapter.author_spectrogram(torch.from_numpy(raw)).detach().cpu().numpy()[:, 0]
    expected = []
    for packet in raw:
        packet = packet.astype(np.complex128) / np.sqrt(np.mean(np.abs(packet.astype(np.complex128)) ** 2))
        _, _, spec = signal.stft(packet, window='boxcar', nperseg=128, noverlap=64,
                                 nfft=128, return_onesided=False, padded=False, boundary=None)
        spec = np.fft.fftshift(spec, axes=0) + 1e-12
        expected.append(np.log10(np.abs(spec[:, 1:] / spec[:, :-1]) ** 2)[38:90])
    np.testing.assert_allclose(output, np.stack(expected), atol=2e-4, rtol=2e-4)


def test_pl_accepts_thresholded_predictions_and_uses_original_u_batch_denominator():
    adapter = module()
    teacher = torch.tensor([[3.0, 0.0], [0.0, 3.0], [0.4, 0.0]], requires_grad=True)
    student = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, 0.0]], requires_grad=True)
    loss, accepted = adapter.pseudo_label_loss(teacher, student, threshold=0.95)
    expected = torch.nn.functional.cross_entropy(student[:2], torch.tensor([0, 1]), reduction='sum') / 3
    assert accepted == 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None
    assert torch.count_nonzero(student.grad[2]).item() == 0


def test_gradient_reversal_reverses_only_the_upstream_gradient():
    adapter = module()
    x = torch.tensor([1.0, -2.0], requires_grad=True)
    (adapter.gradient_reverse(x) * torch.tensor([3.0, 5.0])).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([-3.0, -5.0]))


def test_training_rejects_target_handles_and_unlabeled_tx_truth():
    adapter = module()
    with pytest.raises(ValueError, match='target'):
        adapter.validate_train_config({'source_root': '/source', 'target_root': '/target'})
    with pytest.raises(ValueError, match='(?i)unlabeled'):
        adapter.validate_metadata('U_s', {'rx_i': np.array([0]), 'y': np.array([1])})


def test_packet_transfer_supports_numpy_2_with_older_pytorch(monkeypatch):
    adapter = module()
    packets = np.arange(24, dtype=np.float32).astype(np.complex64).reshape(3, 8)

    def unavailable_bridge(*args, **kwargs):
        raise TypeError('NumPy C bridge unavailable')

    monkeypatch.setattr(torch, 'from_numpy', unavailable_bridge)
    result = adapter._tensor_packets(packets, [0, 2], 'cpu')
    torch.testing.assert_close(result, torch.tensor([list(map(complex, packets[0])),
                                                     list(map(complex, packets[2]))]))


def test_w24_matched_schedule_starts_plain_pl_after_supervised_stage():
    adapter = module()
    assert not adapter.use_pl(96, 'pl')
    assert adapter.use_pl(97, 'pl')
    assert adapter.use_pl(112, 'pl')
    assert not adapter.use_pl(112, 'sup')
    with pytest.raises(ValueError):
        adapter.use_pl(113, 'pl')


def test_source_only_pilot_decides_expansion_before_target_prediction():
    adapter = module()
    assert adapter.next_seeds(0.20) == (2026092701, 2026092703)
    assert adapter.next_seeds(0.1999) == ()


def test_author_model_produces_joint_tx_and_rx_predictions():
    adapter = module()
    model = adapter.AuthorRA().eval()
    with torch.no_grad():
        tx, rx = model(torch.zeros(1, 1, 52, 126))
    assert tx.shape == (1, 10)
    assert rx.shape == (1, 5)
    assert torch.isfinite(tx).all() and torch.isfinite(rx).all()


def test_independent_scorer_rejects_incomplete_prediction_row(tmp_path):
    from experiments.pamf_lora_main.data import TARGET
    from experiments.pamf_lora_main.ra_author_pl_delivery import frozen_row
    import json

    folder = tmp_path / 'pl-2026092702'
    folder.mkdir()
    (folder / 'complete.json').write_text(json.dumps(dict(
        status='PREDICTIONS_FROZEN', seed=2026092702, variant='pl', views=['clean'],
        receivers=list(TARGET), per_receiver=2000, target_truth_read=False)), encoding='utf-8')
    for rx in TARGET[:-1]:
        np.save(folder / f'{rx}__clean__direct.npy', np.zeros(2000, dtype=np.int16))
    with pytest.raises(FileNotFoundError):
        frozen_row(folder, 2026092702, 'pl')


def test_dispatch_freezes_both_pilot_sources_before_first_target_prediction(tmp_path, monkeypatch):
    import json

    adapter = module()
    root = tmp_path / 'runs' / adapter.RUN
    calls = []

    class Done:
        def wait(self):
            return 0

    def job(rt, kind, seed=None, gpu=None, variant=None):
        calls.append((kind, seed, variant))
        if kind == 'train':
            folder = root / 'F' / f'{variant}-{seed}'
            folder.mkdir(parents=True)
            (folder / 'complete.json').write_text(json.dumps({'validation': {'accuracy': .3}}), encoding='utf-8')
        if kind == 'predict':
            assert (root / 'source_decision.json').is_file()
            assert (root / 'F' / f'pl-{adapter.PILOT}' / 'complete.json').is_file()
            assert (root / 'F' / f'sup-{adapter.PILOT}' / 'complete.json').is_file()
        return Done()

    monkeypatch.setattr(adapter, '_job', job)
    monkeypatch.setattr(adapter, '_wait_gpu', lambda *args: 0)
    adapter.dispatch({'run_id': adapter.RUN, 'run_root': str(root)})
    first_predict = next(i for i, row in enumerate(calls) if row[0] == 'predict')
    assert calls[1:first_predict] == [('train', adapter.PILOT, 'pl'), ('train', adapter.PILOT, 'sup')]
    assert len([row for row in calls if row[0] == 'predict']) == 6
    assert json.loads((root / 'state.json').read_text(encoding='utf-8'))['status'] == 'PREDICTIONS_FROZEN'


def test_authorized_gpu_capacity_is_passed_to_scheduler(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import runner

    adapter = module()
    observed = {}

    def available(gpus, max_compute_processes, min_free_mib):
        observed.update(gpus=gpus, cap=max_compute_processes, free=min_free_mib)
        return [6]

    monkeypatch.setattr(runner, 'available', available)
    assert adapter._wait_gpu({'allowed_gpus': [6], 'max_compute_processes': 4},
                             tmp_path / 'state.json', 'train', [], [adapter.PILOT]) == 6
    assert observed == {'gpus': [6], 'cap': 4, 'free': 8192}


def test_pl80_candidate_uses_a_single_pl_row_per_seed():
    from experiments.pamf_lora_main import ra_author_pl80

    assert ra_author_pl80.PL_THRESHOLD == 0.8
    assert ra_author_pl80.VARIANTS == ('pl',)
    assert ra_author_pl80.RUN.endswith('-r04')
