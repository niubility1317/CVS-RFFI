"""Regression checks for matched matrix, source-only PL and GPU admission."""
from pathlib import Path

import torch
import pytest

from experiments.ra_pl095 import plan, runner
from experiments.shen_wisig.runner import SOURCE_FIELDS, pseudo_loss, source_contract


def test_threshold_and_gradient_mask():
    logits = torch.tensor([[10., 0.], [0., 0.]], requires_grad=True)
    loss, accepted = pseudo_loss(logits, 0.95)
    loss.backward()
    assert accepted == 1
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[1].abs().sum() == 0


def test_unregistered_pl_parameters_rejected_before_read():
    config = {field: 'unused' for field in SOURCE_FIELDS}
    config.update(recipe='paper_pdp_half', pl_threshold=.8, pl_start_epoch=26, pl_weight=1.)
    with pytest.raises(ValueError, match='preregistered PL'):
        source_contract(config)


def test_matrix_has_35_paired_settings():
    settings = plan.settings()
    assert len(settings) == 35
    assert all(tuple(row['seeds']) == (2026092701, 2026092702, 2026092703) for row in settings.values())
    assert len({plan.row_name(k, s) for k, v in settings.items() for s in v['seeds']}) == 105


def test_gpu_admission_observes_other_compute_and_own_busy():
    gpu = {7: {'free': 20000, 'compute_processes': 2}, 2: {'free': 12000, 'compute_processes': 1},
           6: {'free': 10999, 'compute_processes': 0}}
    assert runner.available(gpu, set()) == 7
    assert runner.available(gpu, {7}) == 2
    assert runner.available(gpu, {7, 2}) is None


def test_prediction_configs_hide_truth(monkeypatch, tmp_path):
    settings = plan.settings()
    all_tests = {t: {'views_root': '/views/' + t, 'truth': '/truth/' + t}
                 for t in ('cross_rx', 'cross_both', 'cross_date')}
    context = {'handles': {}, 'caches': {}}
    for name, info in settings.items():
        if info['kind'] == 'paper':
            context['handles'][name] = {'source_cache': '/data/' + name, 'tests': all_tests}
            context['caches'][name] = {'LU': {'path': '/restored/' + name}}
    recorded = {}

    def read(path):
        path = str(path).replace('\\', '/')
        if path == str(runner.CONTEXT):
            return context
        if path.endswith('source_contract.json'):
            name = Path(path).parent.name
            spec = settings[name]
            return {'source_rxs': spec.get('source_rxs', [1]), 'source_days': spec.get('source_days', [1]),
                    'counts': spec.get('counts', {}), 'classes': ['a', 'b']}
        if '/configs/score__' in path:
            return {'tests': all_tests}
        raise AssertionError(path)

    def write(path, value):
        recorded[str(path)] = value

    monkeypatch.setattr(runner, 'read', read)
    monkeypatch.setattr(runner, 'write', write)
    jobs = runner.prepare('abc', tmp_path)
    assert len(jobs) == 315
    for job in jobs:
        cfg = recorded[job['config']]
        if job['stage'] == 'train':
            assert cfg['pl_threshold'] == .95 and cfg['pl_start_epoch'] == 26
            assert 'tests' not in cfg
        elif job['stage'] == 'predict':
            assert all(set(view) == {'views_root'} for view in cfg['tests'].values())
        else:
            assert all('truth' in view for view in cfg['tests'].values())
