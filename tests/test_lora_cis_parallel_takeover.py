import signal

import pytest

from experiments.pamf_lora_main import cis_parallel_takeover as takeover


def test_only_free_unoccupied_cards_are_selected(monkeypatch):
    monkeypatch.setattr(takeover.subprocess, 'check_output',
                        lambda *a, **k: '0, 10000\n1, 8191\n2, 14000\n3, 12000\n')
    assert takeover._available([0, 1, 2, 3], {3: object()}) == [2, 0]


def test_recovery_prioritizes_frozen_prediction_then_user_requested_methods():
    jobs = [('train', 'ibrff', 2), ('train', 'sdg', 2), ('predict', 'riei', 2),
            ('train', 'star_b', 2), ('train', 'drift', 2)]
    assert list(takeover._priority(jobs)) == [jobs[2], jobs[3], jobs[1], jobs[4], jobs[0]]


def test_single_seed_removes_only_unstarted_extra_training():
    pilot = takeover.original.PILOT
    jobs = [('train', 'sdg', pilot), ('train', 'riei', 2026092701),
            ('predict', 'riei', 2026092701), ('train', 'star_b', pilot)]
    kept, removed = takeover._single_seed(jobs)
    assert set(kept) == {jobs[0], jobs[2], jobs[3]}
    assert removed == [jobs[1]]


def test_scoring_uses_current_single_seed_scope():
    from experiments.pamf_lora_main.cis_comparison_delivery import expected_seeds
    assert expected_seeds({'requested_seeds': [2026092702]}) == [2026092702]
    assert len(expected_seeds({})) == 3


def test_transfer_resumes_old_controller_if_its_children_do_not_match(monkeypatch, tmp_path):
    for name, value in (('SIGSTOP', 19), ('SIGCONT', 18), ('SIGKILL', 9)):
        monkeypatch.setattr(signal, name, value, raising=False)
    root = tmp_path / 'runs' / 'old'
    release = tmp_path / 'releases' / 'old'
    runtime = {'run_root': str(root), 'release_root': str(release)}
    dispatcher = ['python', '-m', takeover.original.__name__, 'dispatch', str(release / 'runtime.json')]
    state = {'status': 'RUNNING', 'active': {'3': {'kind': 'train', 'method': 'riei', 'seed': 2, 'pid': 44}}}
    calls = []
    monkeypatch.setattr(takeover, '_alive', lambda pid: True)
    monkeypatch.setattr(takeover, '_argv', lambda pid: dispatcher)
    monkeypatch.setattr(takeover, '_children', lambda pid: {44, 55})
    monkeypatch.setattr(takeover.base, '_read', lambda path: state)
    monkeypatch.setattr(takeover.os, 'kill', lambda pid, sig: calls.append((pid, sig)))
    monkeypatch.setattr(takeover.time, 'sleep', lambda _: None)
    with pytest.raises(RuntimeError, match='consistent running queue'):
        takeover._snapshot(33, runtime)
    assert calls == [(33, value) for _ in range(10) for value in (signal.SIGSTOP, signal.SIGCONT)]


def test_transfer_adopts_matching_worker_without_stopping_it(monkeypatch, tmp_path):
    for name, value in (('SIGSTOP', 19), ('SIGCONT', 18), ('SIGKILL', 9)):
        monkeypatch.setattr(signal, name, value, raising=False)
    root = tmp_path / 'runs' / 'old'
    release = tmp_path / 'releases' / 'old'
    runtime = {'run_root': str(root), 'release_root': str(release)}
    dispatcher = ['python', '-m', takeover.original.__name__, 'dispatch', str(release / 'runtime.json')]
    worker = ['python', '-m', takeover.original.__name__, 'train', str(root / 'configs' / 'train-riei-2.json')]
    state = {'status': 'RUNNING', 'active': {'3': {'kind': 'train', 'method': 'riei', 'seed': 2, 'pid': 44}}}
    calls = []
    def kill(pid, sig):
        calls.append((pid, sig))
    monkeypatch.setattr(takeover, '_alive', lambda pid: pid != 33 or (33, signal.SIGKILL) not in calls)
    monkeypatch.setattr(takeover, '_argv', lambda pid: dispatcher if pid == 33 else worker)
    monkeypatch.setattr(takeover, '_children', lambda pid: {44})
    monkeypatch.setattr(takeover.base, '_read', lambda path: state)
    monkeypatch.setattr(takeover.os, 'kill', kill)
    monkeypatch.setattr(takeover.time, 'sleep', lambda _: None)
    assert takeover._snapshot(33, runtime) == state
    assert calls == [(33, signal.SIGSTOP), (33, signal.SIGKILL)]
