import numpy as np

from experiments.pamf_lora_main import shared_fullfusion_target as full
from experiments.pamf_lora_main import shared_directmap_target as direct
from experiments.pamf_lora_main import shared_relaxedmap_target as relaxed
from experiments.pamf_lora_main import shared_spectralmap_target as spectral
from experiments.pamf_lora_main import shared_nativeanchor_target as candidate


def test_positions_exclude_every_earlier_prediction_pool():
    selected = candidate.wisig_target_indices(126000)
    earlier = np.concatenate((np.arange(2000), np.linspace(0, 125999, 2000, dtype=np.int64),
                              full.wisig_target_indices(126000), direct.wisig_target_indices(126000),
                              relaxed.wisig_target_indices(126000), spectral.wisig_target_indices(126000)))
    assert len(selected) == len(np.unique(selected)) == 2000
    assert not np.intersect1d(selected, earlier).size


def test_scope_restores_shared_target_runner():
    old = full.PARENT, full.LORA_START, full.candidate, full.__spec__
    expected = candidate.wisig_target_indices(126000)
    with candidate.target_scope():
        assert full.LORA_START == 1000 and full.PARENT == candidate.PARENT
        assert full.candidate is candidate.candidate and full.__spec__ is candidate.__spec__
        assert np.array_equal(full.wisig_target_indices(126000), expected)
    assert (full.PARENT, full.LORA_START, full.candidate, full.__spec__) == old
