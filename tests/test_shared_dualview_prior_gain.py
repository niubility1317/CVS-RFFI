import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import shared_dualview_prior_gain as method
from experiments.pamf_lora_main import shared_gain_subspace_score as scoring


def test_source_views_are_reordered_by_physical_position():
    first = np.array([90, 12, 51])
    second = np.array([12, 51, 90])
    np.testing.assert_array_equal(second[method.matching_order(first, second)], first)
    for invalid in (np.array([12, 90]), np.array([12, 90, 90]), np.array([12, 90, 52])):
        with pytest.raises(ValueError, match='same unique physical positions'):
            method.matching_order(first, invalid)


def test_only_the_weaker_candidate_receives_distillation_gradients():
    first = torch.zeros(4, 2, requires_grad=True)
    second = torch.zeros_like(first, requires_grad=True)
    anchor_a = torch.tensor([[2., 0.], [0., 0.], [.10, 0.], [2., 0.]], requires_grad=True)
    anchor_b = torch.tensor([[0., 0.], [2., 0.], [.11, 0.], [2., 0.]], requires_grad=True)
    margin_a = anchor_a[:, 0]-anchor_a[:, 1]
    margin_b = anchor_b[:, 0]-anchor_b[:, 1]
    loss = method.paired_distillation(first, second, anchor_a, anchor_b, margin_a, margin_b)
    assert loss.item()>0
    loss.backward()
    first_edited = first.grad.abs().sum(1)>0
    second_edited = second.grad.abs().sum(1)>0
    assert first_edited.tolist()==[False, True, False, False]
    assert second_edited.tolist()==[True, False, False, False]
    assert first.grad[1, 0]<0 and second.grad[0, 0]<0
    assert anchor_a.grad is None and anchor_b.grad is None


def test_frozen_manifest_retains_matched_native_length_and_truth_boundary(tmp_path):
    assert method.fixed_proof('lora')['native_length']==8192
    assert method.fixed_proof('wisig')['native_length']==256
    method.write(tmp_path/'state.json', dict(run_id=method.RUN, status='RUNNING',
                                            datasets=list(method.base.ROWS), target_truth_read=False))
    with pytest.raises(ValueError, match='Both blind matrices must freeze'):
        scoring.frozen_pair(tmp_path, method.PANEL)
