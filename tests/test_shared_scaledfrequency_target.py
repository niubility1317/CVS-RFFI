import numpy as np

from experiments.pamf_lora_main import shared_fullfusion_target as prior
from experiments.pamf_lora_main import shared_scaledfrequency_target as candidate


def test_reuses_exact_development_sample_and_discloses_exposure():
    old = (prior.PARENT, prior.LORA_START, prior.candidate, prior.__spec__,
           prior.WISIG_SELECTION_DESCRIPTION, prior.WISIG_EXPOSURE)
    expected = prior.wisig_target_indices(126000)
    with candidate.target_scope():
        assert prior.LORA_START == 200 and prior.PARENT == candidate.PARENT
        assert prior.candidate is candidate.candidate and prior.__spec__ is candidate.__spec__
        assert np.array_equal(prior.wisig_target_indices(126000), expected)
        assert 'previously exposed' in prior.WISIG_SELECTION_DESCRIPTION
        assert 'previously exposed' in prior.WISIG_EXPOSURE
    assert (prior.PARENT, prior.LORA_START, prior.candidate, prior.__spec__,
            prior.WISIG_SELECTION_DESCRIPTION, prior.WISIG_EXPOSURE) == old
