import numpy as np
import pytest

from experiments.pamf_lora_main import shared_fullfusion_target as previous
from experiments.pamf_lora_main import shared_directmap_target as candidate


def test_wisig_indices_exclude_all_earlier_prediction_pools():
    new = candidate.wisig_target_indices(126000)
    earlier = np.concatenate((np.arange(2000), np.linspace(0, 125999, 2000, dtype=np.int64),
                              previous.wisig_target_indices(126000)))
    assert len(new) == len(np.unique(new)) == 2000
    assert not np.intersect1d(new, earlier).size
    with pytest.raises(ValueError):
        candidate.wisig_target_indices(125999)


def test_patched_scope_restores_previous_module():
    old = previous.PARENT, previous.LORA_START, previous.candidate, previous.__spec__
    with candidate.target_scope():
        assert previous.LORA_START == 400
        assert previous.PARENT == candidate.PARENT
        assert previous.candidate is candidate.candidate
        assert previous.__spec__ is candidate.__spec__
    assert (previous.PARENT, previous.LORA_START, previous.candidate, previous.__spec__) == old
