import numpy as np

from experiments.pamf_lora_main import shared_fullfusion_target as full
from experiments.pamf_lora_main import shared_allpriors_target as prior
from experiments.pamf_lora_main import shared_hardpseudo_target as candidate


def test_scope_binds_hardpseudo_checkpoint_and_exposed_packets():
    old = full.PARENT, full.LORA_START, full.candidate, full.__spec__
    previous = prior.PARENT, prior.candidate, prior.__spec__
    expected = full.wisig_target_indices(126000)
    with candidate.target_scope():
        assert full.PARENT == candidate.PARENT and full.candidate is candidate.candidate
        assert full.candidate.ALL_PRIORS and full.candidate.NATIVE_LORA_GAIN
        assert full.LORA_START == 200 and full.__spec__ is candidate.__spec__
        assert np.array_equal(full.wisig_target_indices(126000), expected)
        assert 'previously exposed' in full.WISIG_EXPOSURE
    assert (full.PARENT, full.LORA_START, full.candidate, full.__spec__) == old
    assert (prior.PARENT, prior.candidate, prior.__spec__) == previous
