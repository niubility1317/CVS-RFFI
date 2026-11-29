import torch

from experiments.pamf_lora_main.shared_source_pseudolabel import source_pseudo_ce


def test_only_confident_clean_teacher_predictions_supervise_output():
    clean = torch.tensor([[8., 0., -2.], [0., 0., 0.], [0., 7., -1.]], requires_grad=True)
    restored = torch.tensor([[1., 0., 0.], [0., 0., 0.], [0., 1., 0.]], requires_grad=True)
    loss, accepted = source_pseudo_ce(clean, restored)
    expected = torch.nn.functional.cross_entropy(restored[[0, 2]], torch.tensor([0, 1]))
    torch.testing.assert_close(loss, expected)
    assert accepted.tolist() == [True, False, True]
    loss.backward()
    assert clean.grad is None and restored.grad is not None
    assert restored.grad[1].abs().sum() == 0


def test_empty_confident_set_has_finite_zero_loss_and_gradient():
    clean = torch.zeros(2, 3)
    restored = torch.randn(2, 3, requires_grad=True)
    loss, accepted = source_pseudo_ce(clean, restored)
    assert not accepted.any() and loss.item() == 0
    loss.backward()
    assert torch.isfinite(restored.grad).all() and restored.grad.abs().sum() == 0


def test_wrong_restored_prediction_receives_fixed_source_weight():
    clean = torch.tensor([[8., 0.], [0., 8.], [0., 0.]])
    restored = torch.tensor([[2., 0.], [2., 0.], [3., 0.]], requires_grad=True)
    loss, accepted = source_pseudo_ce(clean, restored, wrong_weight=5.)
    ce = torch.nn.functional.cross_entropy(restored[:2], torch.tensor([0, 1]), reduction='none')
    torch.testing.assert_close(loss, (ce[0] + 5*ce[1]) / 2)
    assert accepted.tolist() == [True, True, False]
    loss.backward()
    assert restored.grad[2].abs().sum() == 0


def test_joint_expert_failure_loss_uses_only_confident_both_wrong_source():
    from experiments.pamf_lora_main.shared_source_pseudolabel import joint_expert_failure_ce
    clean = torch.tensor([[8., 0.], [8., 0.], [0., 0.], [0., 8.]], requires_grad=True)
    first = torch.tensor([[0., 4.], [8., 0.], [0., 4.], [4., 0.]])
    second = torch.tensor([[0., 4.], [0., 4.], [0., 4.], [4., 0.]])
    output = torch.tensor([[0., 1.], [0., 1.], [0., 1.], [1., 0.]], requires_grad=True)
    loss, hard = joint_expert_failure_ce(clean, first, second, output)
    assert hard.tolist() == [True, False, False, True]
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(output[[0, 3]], torch.tensor([0, 1])))
    loss.backward()
    assert clean.grad is None
    assert output.grad[1:3].abs().sum() == 0
    assert output.grad[[0, 3]].abs().sum() > 0


def test_joint_expert_failure_empty_batch_has_finite_zero_gradient():
    from experiments.pamf_lora_main.shared_source_pseudolabel import joint_expert_failure_ce
    clean = torch.tensor([[8., 0.]])
    output = torch.randn(1, 2, requires_grad=True)
    loss, hard = joint_expert_failure_ce(clean, clean, clean, output)
    assert not hard.any() and loss.item() == 0
    loss.backward()
    assert torch.isfinite(output.grad).all() and output.grad.abs().sum() == 0


def test_joint_failure_teacher_signals_match_original_expert_input_scales():
    from experiments.pamf_lora_main.shared_fullfusion_run import joint_failure_signals
    scale = torch.tensor([[3.]])
    clean = torch.tensor([[2+0j, 3+0j]])
    received = torch.tensor([[1+0j, 2+0j]])
    restored = torch.tensor([[4+0j, 5+0j]])
    calls = []
    def r17(x):
        calls.append(('r17', x.clone()))
        return x * 2, None
    def gain(x):
        calls.append(('gain', x.clone()))
        return x * 4
    for native in (True, False):
        calls.clear()
        c, first, second, out = joint_failure_signals(clean, received, restored, scale, r17, gain, native)
        torch.testing.assert_close(c, clean * scale)
        torch.testing.assert_close(calls[0][1], received * scale)
        torch.testing.assert_close(calls[1][1], received * scale if native else received)
        torch.testing.assert_close(first, received * scale * 2)
        torch.testing.assert_close(second, received * scale * 4)
        torch.testing.assert_close(out, restored * scale)


def test_joint_failure_target_uses_its_own_frozen_candidate():
    from experiments.pamf_lora_main import shared_jointfailure_run as candidate
    from experiments.pamf_lora_main import shared_jointfailure_target as target
    from experiments.pamf_lora_main import shared_fullfusion_target as base
    before = base.candidate
    with target.target_scope():
        assert base.candidate is candidate
        assert base.PARENT == candidate.RUN
        assert not candidate.MULTI_GUARD
    assert base.candidate is before
