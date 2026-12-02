import numpy as np
import pytest

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import dura_real_gain_formal_score as score
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_long as long


def test_short_fit_and_foreign_run_cannot_bind_to_predictions(tmp_path):
    proof = long.fit_contract('lora', 'release-commit')
    assert proof['steps'] == 4800
    assert proof['seed'] == long.short.SEEDS['lora']
    for changed in ({'steps': 1200}, {'run_id': 'foreign-run'}, {'code_commit': 'other'}):
        write(tmp_path / 'fit.json', dict(proof, **changed), exclusive=False)
        with pytest.raises(ValueError, match='fixed final source fit'):
            long.source_fit(tmp_path, 'lora', 'release-commit')
    write(tmp_path / 'fit.json', proof, exclusive=False)
    assert long.source_fit(tmp_path, 'lora', 'release-commit') == proof


def test_both_exact_truth_blind_matrices_required(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    state = dict(status='PREDICTIONS_FROZEN', run_id=long.RUN, target_truth_read=False)
    write(tmp_path / 'state.json', state)
    for dataset, count in (('lora', 30000), ('wisig', 168000)):
        proof = dict(status='PREDICTIONS_FROZEN', source_run=long.RUN, target_truth_read=False,
                     views=list(long.formal.VIEWS), count=count, mode='fusion')
        path = tmp_path / dataset / 'predictions-frozen.json'
        write(path, dict(proof, target_truth_read=(dataset == 'wisig')))
    with pytest.raises(ValueError, match='without target truth'):
        long.qualified_scoring(tmp_path)
    write(path, proof, exclusive=False)
    long.qualified_scoring(tmp_path)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(ValueError, match='CPU-only'):
        long.qualified_scoring(tmp_path)


def test_prediction_devices_keep_session_capacity_and_own_slot():
    inventory = [('7', 'seven', '12000'), ('3', 'three', '7800'), ('5', 'five', '8192'),
                 ('2', 'two', '16000'), ('6', 'six', '14000')]
    contexts = [('seven', '11'), ('seven', '12'), ('two', '21'), ('six', '33'), ('six', '33')]
    assert long.eligible_devices(inventory, contexts, own_devices={2}) == [5, 6]


def test_budget_comparison_adds_paired_counts_without_changing_acceptance():
    labels = np.zeros(2, dtype=np.int16)
    accurate = np.zeros((len(score.VIEWS), 2), dtype=np.int16)
    candidate = accurate.copy()
    candidate[0, 0] = 1
    previous = accurate.copy()
    previous[0, 1] = 1
    predictions = dict.fromkeys(score.MODES, accurate)
    predictions.update(candidate=candidate, previous_1200=previous)
    result = score.summarize(predictions, labels, {'receiver': np.array(['rx', 'rx'])}, '')
    assert result['paired']['previous_1200']['clean']['repaired'] == 1
    assert result['paired']['previous_1200']['clean']['harmed'] == 1
    assert result['numeric_acceptance'] == {'clean': False, 'six': True, 'low_urban': True}



def test_windows_publisher_creates_posix_remote_dependencies(tmp_path, monkeypatch):
    context = tmp_path / 'context.json'
    write(context, {'project': '/ordinary/project', 'python': '/ordinary/env/python', 'frozen_sources': {}})
    found = {}

    def capture(repo, output, runtime, ssh, **kwargs):
        found.update(runtime)

    monkeypatch.setattr(long, 'release', capture)
    monkeypatch.setattr(long, 'release_commit', lambda repo: 'commit')
    long.publish(tmp_path, tmp_path / 'out', context, tmp_path / 'ssh')
    assert found['external_releases']
    assert all(path.startswith('/ordinary/project/') and '\\' not in path for path in found['external_releases'])



def test_only_the_live_verified_evaluation_instance_is_excluded(monkeypatch):
    monkeypatch.setattr(long, 'process_start', lambda pid: 'original' if pid == 'eval' else 'reused')
    inventory = [('7', 'seven', '12000'), ('3', 'three', '15000')]
    contexts = [('seven', 'eval'), ('seven', 'train'), ('three', 'same-pid'), ('three', 'train')]
    verified = {'eval': {'gpu': 7, 'start': 'original'}, 'same-pid': {'gpu': 3, 'start': 'original'}}
    result = long.training_contexts(inventory, contexts, verified)
    assert long.eligible_devices(inventory, result, set()) == [7]
