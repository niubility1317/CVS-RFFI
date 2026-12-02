import numpy as np
import pytest

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_formal as formal


def test_registered_lora_receivers_are_covered_once():
    roster = [rx for shard in range(2) for rx in formal.lora_receivers(shard, 2)]
    assert len(roster) == len(set(roster)) == 15
    assert set(roster) == set(formal.TARGET)


def test_wisig_freeze_preserves_physical_order(tmp_path, monkeypatch):
    monkeypatch.setattr(formal, 'WISIG_COUNT', 7)
    reference = tmp_path / 'reference'
    reference.mkdir()
    ids = np.array(['e', 'a', 'g', 'd', 'b', 'f', 'c'])
    np.save(reference / 'physical_ids.npy', ids, allow_pickle=False)
    monkeypatch.setattr(formal, 'wisig_reference', lambda rt: reference)
    result = tmp_path / 'run'
    result.mkdir()
    for shard in range(2):
        start, end = formal.wisig_span(shard, 2)
        shard_info = dict(status='PREDICTIONS_FROZEN', shard=shard, views=list(formal.VIEWS),
                          target_truth_read=False, start=start, end=end)
        write(result / f'shard-{shard}-frozen.json', shard_info)
        for scene in formal.VIEWS:
            vector = np.full(end - start, shard + 2, dtype=np.int16)
            np.save(result / f'{shard}__{scene}.npy', vector, allow_pickle=False)
    formal.freeze(dict(dataset='wisig', run_root=str(result)))
    np.testing.assert_array_equal(np.load(result / 'physical_ids.npy', allow_pickle=False), ids)
    np.testing.assert_array_equal(np.load(result / 'clean.prediction.npy', allow_pickle=False), [2, 2, 2, 3, 3, 3, 3])
    assert read(result / 'predictions-frozen.json')['count'] == len(ids)


def test_truth_side_requires_both_frozen_selected_candidates(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    lora, wisig = (tmp_path / name for name in ('lora', 'wisig'))
    for dataset, root, count in (('lora', lora, 30000), ('wisig', wisig, 168000)):
        root.mkdir()
        meta = dict(status='PREDICTIONS_FROZEN', views=list(formal.VIEWS), target_truth_read=False,
                    count=count, mode='fusion', source_run='unrelated')
        if dataset == 'lora':
            meta['source_run'] = formal.screened.RUNS[dataset]
        write(root / 'predictions-frozen.json', meta)
    with pytest.raises(ValueError, match='both qualified'):
        formal.qualified_scoring(lora, wisig)
