import subprocess
import sys

import pytest

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import dura_real_gain_relative_map_formal as selected


def test_formal_fit_requires_this_runs_final_source_only_weights(tmp_path):
    contract = selected.fit_contract('wisig', 'release')
    assert contract['seed'] == selected.FIT_SEEDS['wisig']
    assert contract['steps'] == 4800
    proof = dict(contract, status='FIT_FROZEN', selection='fixed final source step')
    path = tmp_path / 'fit.json'
    for change in ({'steps': selected.pilot.STEPS}, {'run_id': selected.pilot.RUN},
                   {'seed': selected.pilot.FIT_SEEDS['wisig']}, {'code_commit': 'foreign'},
                   {'target_read': True}):
        write(path, dict(proof, **change), exclusive=False)
        with pytest.raises(ValueError, match='final source-only'):
            selected.check_fit(tmp_path, 'wisig', 'release')
    write(path, proof, exclusive=False)
    assert selected.check_fit(tmp_path, 'wisig', 'release') == proof


def test_publish_only_packets_reference_does_not_shadow_frozen_source_imports():
    check = (f'import sys; import {selected.MODULE}; '
             "assert 'experiments.pamf_lora_main.dura_real_gain_crossfit_screen' not in sys.modules")
    subprocess.run([sys.executable, '-c', check], check=True)


def test_prediction_worker_uses_same_selected_recovery_for_both_datasets(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '7')
    monkeypatch.setattr(selected.full.formal, 'predict', lambda rt, shard, **kw: calls.append((rt, shard, kw)))
    for dataset in ('lora', 'wisig'):
        selected.worker({'run_root': str(tmp_path)}, f'{dataset}-1', 7)
    assert [(rt['dataset'], rt['run_root'], shard) for rt, shard, _ in calls] == [
        (dataset, str(tmp_path / dataset), 1) for dataset in ('lora', 'wisig')]
    assert all(kwargs['bind_recovery'] is selected.bind_frozen_recovery for _, _, kwargs in calls)
