import numpy as np
import pytest

from experiments.pamf_lora_main import shared_fullfusion_target as pilot


def test_new_target_positions_exclude_both_prior_pools():
    selected = pilot.wisig_target_indices(126000)
    previous = np.union1d(np.arange(2000), np.linspace(0, 125999, 2000, dtype=np.int64))
    assert len(selected) == 2000 and len(np.unique(selected)) == 2000
    assert not np.intersect1d(selected, previous).size
    assert pilot.LORA_START == 200 and pilot.LORA_N == 200
    with pytest.raises(ValueError):
        pilot.wisig_target_indices(125999)


def test_candidate_uses_full_fusion_and_registered_receiver():
    assert pilot.PARENT == '20261128-phase1-shared-fullfusion-gain-s2026112957-r01'
    assert pilot.candidate.SharedPhysicalSolveGain.__name__ == 'SharedPhysicalSolveGain'
    assert pilot.WISIG_RX == 0 and pilot.WISIG_RX_LABEL == '1-1'
