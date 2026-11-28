import torch

from experiments.pamf_lora_main.shared_calibrated_choice import (
    Reliability, choices, choose, features, pseudo_targets,
)


def test_alignment_and_choice_are_per_packet():
    real = torch.tensor([[1+0j, 2+0j], [2+0j, 1+0j]])
    r17 = 1j * real
    inputs = choices(real, r17, real)
    torch.testing.assert_close(inputs[3], real)
    selected = choose(inputs, torch.tensor([[0., 3., 0., 0.], [0., 0., 0., 2.]]))
    torch.testing.assert_close(selected[0], r17[0])
    torch.testing.assert_close(selected[1], real[1])


def test_features_and_teacher_targets_use_only_current_batch():
    logits = torch.tensor([[[4., 0.], [0., 4.], [2., 0.], [0., 1.]]])
    x = features(logits)
    assert x.shape == (1, 4, 8)
    labels, accepted = pseudo_targets(torch.tensor([[6., 0.]]), logits)
    assert labels.tolist() == [[True, False, True, False]]
    assert accepted.tolist() == [True]
    score = Reliability()(x)
    assert score.shape == (1, 4)
    assert torch.isfinite(score).all()


def test_target_scope_installs_calibrated_candidate_without_truth_access():
    from experiments.pamf_lora_main import shared_calibrated_run as candidate
    from experiments.pamf_lora_main import shared_calibrated_target as target
    from experiments.pamf_lora_main import shared_fullfusion_target as base
    before = base.candidate
    with target.target_scope():
        assert base.candidate is candidate
        assert candidate.TARGET_REQUIRED_FILES == ('fit.json', 'gain.pt')
    assert base.candidate is before
