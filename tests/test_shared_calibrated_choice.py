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


def test_pairrank_target_uses_its_own_candidate():
    from experiments.pamf_lora_main import shared_pairrank_run as candidate
    from experiments.pamf_lora_main import shared_pairrank_target as target
    from experiments.pamf_lora_main import shared_fullfusion_target as base
    before = base.candidate
    with target.target_scope():
        assert base.candidate is candidate
        assert base.PARENT == candidate.RUN
    assert base.candidate is before


def test_pairwise_loss_ranks_only_disagreeing_pseudolabels():
    from experiments.pamf_lora_main.shared_calibrated_choice import pairwise_loss
    scores = torch.zeros(2, 4, requires_grad=True)
    hits = torch.tensor([[True, False, True, False], [True, True, True, True]])
    loss = pairwise_loss(scores, hits, torch.tensor([True, True]))
    loss.backward()
    assert (scores.grad[0, [0, 2]] < 0).all()
    assert (scores.grad[0, [1, 3]] > 0).all()
    assert (scores.grad[1] == 0).all()


def test_pairwise_loss_excludes_unaccepted_teacher_pseudolabels():
    from experiments.pamf_lora_main.shared_calibrated_choice import pairwise_loss
    scores = torch.zeros(1, 4, requires_grad=True)
    loss = pairwise_loss(scores, torch.tensor([[True, False, True, False]]), torch.tensor([False]))
    loss.backward()
    assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_physical_features_describe_each_current_packet_branch():
    from experiments.pamf_lora_main.shared_calibrated_choice import physical_features
    received = torch.tensor([[1+0j, 1+0j], [2+0j, 2+0j]])
    signals = (received, received * 2, received * 1j, received * .5)
    x = physical_features(signals)
    assert x.shape == (2, 4, 4)
    assert torch.isfinite(x).all()
    torch.testing.assert_close(x[0], x[1])
    torch.testing.assert_close(x[:, 0, 0], torch.zeros(2))
    assert (x[:, 1, 0] > 0).all()


def test_physicalrank_target_uses_its_own_candidate():
    from experiments.pamf_lora_main import shared_physicalrank_run as candidate
    from experiments.pamf_lora_main import shared_physicalrank_target as target
    from experiments.pamf_lora_main import shared_fullfusion_target as base
    before = base.candidate
    with target.target_scope():
        assert base.candidate is candidate
        assert base.PARENT == candidate.RUN
    assert base.candidate is before


def test_spectral_encoder_handles_both_packet_lengths_and_trains():
    from experiments.pamf_lora_main.shared_calibrated_choice import spectral_features, SpectrumReliability
    model = SpectrumReliability()
    for length in (256, 8192):
        received = torch.randn(2, length, dtype=torch.complex64)
        signals = (received, received * 2, received * 1j, received * .5)
        x = spectral_features(signals)
        assert x.shape == (2, 4, 4, 256)
        torch.testing.assert_close(x, spectral_features(tuple(y * 3 for y in signals)), rtol=1e-5, atol=1e-5)
        scores = model(torch.zeros(2, 4, 12), x)
        assert scores.shape == (2, 4)
        assert torch.isfinite(scores).all()
        scores.sum().backward()
        assert model.spectral[0].weight.grad.abs().sum() > 0


def test_spectrumrank_target_uses_its_own_candidate():
    from experiments.pamf_lora_main import shared_spectrumrank_run as candidate
    from experiments.pamf_lora_main import shared_spectrumrank_target as target
    from experiments.pamf_lora_main import shared_fullfusion_target as base
    before = base.candidate
    with target.target_scope():
        assert base.candidate is candidate
        assert base.PARENT == candidate.RUN
    assert base.candidate is before
