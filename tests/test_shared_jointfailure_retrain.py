import numpy as np
import pytest
import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import shared_jointfailure_retrain as retrain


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
