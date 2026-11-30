import pytest
import json

from experiments.pamf_lora_main import shared_fresh_score_barrier as barrier

all_frozen = barrier.all_frozen


def test_gpu_requeue_changes_only_innovation_formal_identity():
    fresh = barrier.fresh
    assert fresh.run_id('innovation', 'formal').endswith('-r02')
    assert fresh.run_id('innovation', 'train').endswith('-r01')
    assert fresh.run_id('extended', 'formal').endswith('-r01')
    assert barrier.score_run('innovation').endswith('-r03')
    assert barrier.score_run('extended').endswith('-r03')


def test_truth_stays_closed_until_both_complete():
    frozen = {'status': 'ALL_FORMAL_PREDICTIONS_FROZEN', 'target_truth_read': False}
    waiting = {'status': 'CANDIDATE_PREDICTING', 'target_truth_read': False}
    assert not all_frozen({'extended': waiting, 'innovation': frozen})
    assert not all_frozen({'extended': frozen, 'innovation': waiting})
    assert all_frozen({'extended': frozen, 'innovation': frozen})
    assert not all_frozen({'extended': frozen, 'innovation': {**frozen, 'target_truth_read': True}})


def test_failed_or_missing_candidate_never_opens_truth():
    frozen = {'status': 'ALL_FORMAL_PREDICTIONS_FROZEN', 'target_truth_read': False}
    with pytest.raises(ValueError):
        all_frozen({'innovation': frozen})
    with pytest.raises(RuntimeError):
        all_frozen({'innovation': frozen, 'extended': {'status': 'FAILED'}})


def test_local_barrier_failure_is_visible_without_reading_truth(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError('candidate failed')
    monkeypatch.setattr(barrier, 'await_local', fail)
    root = tmp_path/'local'
    with pytest.raises(RuntimeError, match='candidate failed'):
        barrier.watch_local('innovation', tmp_path/'ssh', '/unused', root, tmp_path/'dataset', tmp_path/'exposure')
    state = json.loads((root/'state.json').read_text(encoding='utf-8'))
    assert state['status'] == 'FAILED' and state['truth_read'] is False
