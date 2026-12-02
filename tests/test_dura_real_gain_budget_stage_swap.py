import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import dura_real_gain_budget_stage_swap as swap


def test_stage_swap_exactly_isolates_each_learned_group():
    names = {name: prefix + 'weight' for name, prefix in swap.BLOCKS.items()}
    short = dict.fromkeys(names.values(), torch.tensor([1.]))
    short['feature_center'] = torch.tensor([4.])
    long = dict(short, **dict.fromkeys(names.values(), torch.tensor([2.])))
    blocks = swap.stage_states(short, long)
    for name, state in blocks.items():
        assert tuple(state) == (names[name],)
        assert state[names[name]].item() == 2.
    with pytest.raises(ValueError, match='Frozen observation'):
        swap.stage_states(short, dict(long, feature_center=torch.tensor([5.])))


def test_two_frozen_prediction_roots_gated_before_opening_any_archive(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    lora, wisig = (tmp_path / d for d in swap.DATASETS)
    for side, directory in zip(swap.DATASETS, (lora, wisig), strict=True):
        directory.mkdir()
        archived_lora = dict(swap.panel({},'lora'), run_id=swap.LORA_ARCHIVE)
        write(directory/'panel.json', archived_lora if side == 'lora' else dict(
            run_id=swap.RUN, count=swap.COUNTS[side], dataset=side, receiver=swap.RX[side],
            seed=swap.SEEDS[side], status='FIXED_BEFORE_PREDICTION'))
        write(directory/'screen-frozen.json', dict(run_id=swap.LORA_ARCHIVE if side=='lora' else swap.RUN, status='PREDICTIONS_FROZEN',
             dataset=side, count=swap.COUNTS[side], views=list(swap.VIEWS), arms=list(swap.BLOCKS),
             target_truth_read=(side == 'wisig'), target_fitting=False))
        np.savez(directory/'predictions.npz', **{
            f'{view}__{arm}': np.zeros(swap.COUNTS[side],dtype=np.int16)
            for view in swap.VIEWS for arm in swap.BLOCKS})
    def invalid(*_):
        raise AssertionError('The old original predictions were opened before both matrices froze')
    monkeypatch.setattr(swap, 'archived', invalid)
    with pytest.raises(ValueError, match='truth-blind views'):
        swap.score(SimpleNamespace(dataset='lora', screen=lora, other_screen=wisig))


def test_attribution_counts_incremental_errors_from_full_long_budget():
    labels = np.zeros(4, dtype=np.int16)
    all_ok = np.zeros_like(labels)
    short = np.array([0, 0, 1, 1], dtype=np.int16)
    long = np.array([1, 1, 0, 0], dtype=np.int16)
    attempted = np.array([1, 0, 0, 1], dtype=np.int16)
    predictions = {key:dict.fromkeys(swap.VIEWS, val) for key,val in (
        ('short_1200',short),('long_4800',long),('candidate',attempted),('dura',all_ok),('real_gain',all_ok),
        ('prior_1',short),('prior_2',short),('real_gain_head',short))}
    result = swap.summarize('lora', predictions, labels, receiver='n210_1', seed=19)
    low = result['stage_attribution']['practical_low_urban']
    assert (low['long_harmed'],low['long_repaired'],low['harm_reproduced_by_any'],low['repair_reproduced_by_any']) == (2,2,1,1)
    assert low['interventions']['candidate']['vs_short']['net'] == 0


def test_worker_entrypoint_does_not_preload_the_frozen_parent_dependency():
    from experiments.pamf_lora_main import dura_real_gain_stage_readout as readout

    subprocess.run((sys.executable, '-c',
        "import importlib,sys; importlib.import_module('"+readout.MODULE+"'); "
        "assert 'experiments.pamf_lora_main.dura_real_gain_fit' not in sys.modules; "
        "assert 'experiments.pamf_stage2_inference.engine' not in sys.modules"), check=True)


def test_stage_readout_rejects_missing_arm_before_scoring():
    from experiments.pamf_lora_main import dura_real_gain_stage_readout as readout

    predictions = {f'{view}__{name}': np.zeros(swap.COUNTS['wisig'], dtype=np.int16)
                   for view in readout.preceding.VIEWS['wisig'] for name in readout.ARMS['wisig']}
    readout.validate(predictions, 'wisig')
    predictions.pop('practical_low_suburban__dura_stage1')
    with pytest.raises(ValueError, match='before truth'):
        readout.validate(predictions, 'wisig')



def test_n210_prediction_uses_the_formal_lora_iq_reader(monkeypatch):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main import w24_joint_pamf

    expected = object()

    def checked_reader(runtime, panel, loader, *, batch_size):
        assert loader is w24_joint_pamf
        assert callable(loader.target_contract) and callable(loader.native)
        assert (panel['receiver'], batch_size) == ('n210_1', 32)
        return expected

    monkeypatch.setattr(screen, 'lora_observations', checked_reader)
    assert swap.target_batches({}, swap.panel({}, 'lora'), 32) is expected


def test_wisig_receiver_is_verified_on_exact_scored_physical_rows():
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import verified_receiver_rows

    wrong = [{'receiver':'20-1','day':'2021_03_08'}] * 3
    with pytest.raises(ValueError,match='20-1'):
        verified_receiver_rows(wrong, swap.RX['wisig'])
    exact = [{'receiver':'14-7','day':'2021_03_08'}] * 3
    assert verified_receiver_rows(exact, swap.RX['wisig']) == {
        'receiver':'14-7','count':3,'dates':{'2021_03_08':3}}
