import torch

from experiments.pamf_lora_main.shared_fullfusion_run import paired_action_consistency
from experiments.pamf_lora_main import shared_actionpair_target as pilot
from experiments.pamf_lora_main import shared_fullfusion_target as full


def test_pair_loss_matches_observation_scale_and_trains_action():
    gain = torch.nn.Parameter(torch.tensor(.7))
    clean = torch.tensor([[1 + 2j, 2 - 1j]], dtype=torch.complex64)
    observed = 1.4 * clean
    loss = paired_action_consistency(lambda z: gain * z, clean, observed)
    loss.backward()
    assert gain.grad is not None and gain.grad < 0
    scaled = paired_action_consistency(lambda z: gain * z, clean * 3, observed * 3)
    torch.testing.assert_close(loss, scaled)
    assert paired_action_consistency(lambda z: 1.4 * z, clean, observed) < 1e-12


def test_target_binds_actionpair_candidate():
    with pilot.target_scope():
        assert full.PARENT == pilot.PARENT and full.candidate is pilot.candidate
        assert full.candidate.TRAIN_REAL and full.candidate.TRAIN_ACTION
