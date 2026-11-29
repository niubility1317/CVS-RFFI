import pytest

from experiments.pamf_lora_main.shared_fresh_score_barrier import all_frozen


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
