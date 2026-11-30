import numpy as np
import pytest
import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import shared_jointfailure_retrain as retrain
from experiments.pamf_lora_main import shared_jointfailure_retrain_formal as formal
from experiments.pamf_lora_main.shared_jointfailure_formal_score import lora_heldout


def test_generic_lora_uses_repeatable_legal_source_pairs(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    source = (rng.normal(size=(24,8192))+1j*rng.normal(size=(24,8192))).astype(np.complex64)
    ids = np.r_[0:20, 22:24]
    monkeypatch.setattr(retrain, 'POOL', 18)
    monkeypatch.setattr(retrain, 'DEVICE', 'cpu')
    monkeypatch.setattr(retrain, 'as_complex', lambda packet: torch.tensor(packet))
    shapes = []
    reader = lambda c, y: shapes.append((c.shape,y.shape))
    results = [retrain.generic_pool(source, ids, reader, tmp_path/f'{i}.npy') for i in range(2)]
    for first, second in zip(*[result[:2] for result in results], strict=True):
        np.testing.assert_array_equal(first, second)
    chosen = np.load(tmp_path/'0.npy', allow_pickle=False)
    assert len(np.unique(chosen))==18 and set(chosen)<=set(ids)
    assert sum(results[0][2].values())==18
    assert shapes==[((16,8192),(16,8192))]*2


def test_training_rejects_other_output_root(tmp_path):
    runtime = tmp_path/'runtime.json'
    write(runtime, dict(run_id=retrain.RUN, project=str(tmp_path), run_root=str(tmp_path/'existing')))
    with pytest.raises(ValueError, match='registered'):
        retrain.run_runtime(runtime)


def test_formal_shards_keep_the_full_registered_matrix():
    rows = formal.registered_receivers()
    plan = formal.fixed_shards(rows)
    assert tuple(member for row in plan.values() if row['dataset']=='lora' for member in row['members'])==rows
    assert tuple(member for row in plan.values() if row['dataset']=='wisig' for member in row['members'])==('cross_rx','cross_both')


def test_frozen_wisig_can_predict_while_lora_is_still_training(tmp_path,monkeypatch):
    from experiments.cric_dura_comparison.io import read

    runs = tmp_path/'runs'
    source = runs/retrain.RUN
    prior = runs/formal.BASELINE
    root = runs/formal.RUN
    source.mkdir(parents=True)
    prior.mkdir()
    write(source/'state.json',dict(status='RUNNING'))
    write(prior/'state.json',dict(status='ALL_FORMAL_PREDICTIONS_FROZEN',target_truth_read=False))
    runtime = tmp_path/'runtime.json'
    write(runtime,dict(run_id=formal.RUN,project=str(tmp_path),run_root=str(root),python='python'))
    ordered = []

    class Process:
        def __init__(self,args,**kwargs):
            row = args[-1]
            spec = read(root/(row+'.json'))
            ordered.append(spec['dataset'])
            write(root/(row+'-complete.json'),dict(spec,status='SHARD_FROZEN',truth_read=False))
            self.pid = len(ordered)

        def poll(self):
            return 0

    monkeypatch.setattr(formal,'free_gpus',lambda: [2,3,5,7])
    monkeypatch.setattr(formal,'source_ready',lambda path,ds: ds=='wisig' or read(source/'state.json')['status']=='SOURCE_FROZEN')
    monkeypatch.setattr(formal,'sleep',lambda seconds: write(source/'state.json',dict(status='SOURCE_FROZEN'),exclusive=False))
    monkeypatch.setattr(formal.original,'verify_complete',lambda *args: None)
    monkeypatch.setattr(formal.subprocess,'Popen',Process)
    formal.dispatch(runtime)
    assert ordered==['wisig','wisig','lora','lora']
    assert read(root/'state.json')['status']=='ALL_FORMAL_PREDICTIONS_FROZEN'


def test_lora_heldout_preserves_archive_order_and_rejects_wrong_receiver():
    prefix = dict(receiver='b200_2',positions_start=0,positions_end_exclusive=1200)
    extra = dict(receiver='n210_1',positions_start=1000,positions_end_exclusive=1600)
    masks = lora_heldout(('b200_2','n210_1'),dict(lora=prefix,lora_additional=[extra]))
    assert masks['b200_2'].sum()==800 and masks['n210_1'].sum()==1400
    with pytest.raises(ValueError,match='development positions'):
        lora_heldout(('b200_2','n210_1'),dict(lora=prefix,lora_additional=[dict(extra,receiver='wrong')]))


def test_formal_scorer_passes_lora_dataset_path_and_restores_old_key(tmp_path,monkeypatch):
    from experiments.pamf_lora_main import shared_jointfailure_formal_score as scoring

    captured = []
    marker = tmp_path/'state.json'
    write(marker,dict(run_id=formal.RUN))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    monkeypatch.setattr(scoring,'score_lora',lambda **kwargs: captured.append((scoring.formal.PARENT,kwargs)))
    source = tmp_path/'target'
    old = formal.original.PARENT
    formal.score('lora',root=tmp_path,dataset=source)
    assert captured==[(retrain.RUN,dict(root=tmp_path,dataset=source))]
    assert formal.original.PARENT==old
