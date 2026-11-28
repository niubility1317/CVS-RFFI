import torch

from experiments.pamf_action_restore.models import ActionRestorer
from experiments.pamf_reception_restore.models import ReceptionUNet
from experiments.pamf_unrolled_restore.models import UnrolledRestorer
from experiments.pamf_lora_main.shared_action_training import differentiable_wisig_outputs
from experiments.pamf_lora_main import shared_action_target as pilot
from experiments.pamf_lora_main import shared_fullfusion_target as full


def test_wisig_forward_matches_original_and_action_receives_gradient():
    torch.manual_seed(16)
    model = UnrolledRestorer('unroll_unshared', ActionRestorer(ReceptionUNet())).eval()
    model.frozen.estimator.requires_grad_(True)
    x = torch.randn(1, 2, 256)
    with torch.no_grad():
        expected = model.training_outputs(x)[0]
    actual, _, _, _ = differentiable_wisig_outputs(model, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad, = torch.autograd.grad(actual.square().mean(), model.frozen.estimator.global_head.weight)
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_pilot_binds_action_checkpoint():
    old = full.PARENT, full.candidate
    with pilot.target_scope():
        assert full.PARENT == pilot.PARENT
        assert full.candidate is pilot.candidate
        assert full.candidate.TRAIN_ACTION and full.candidate.ALL_PRIORS
    assert (full.PARENT, full.candidate) == old
