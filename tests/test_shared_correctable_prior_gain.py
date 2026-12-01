import torch

from experiments.pamf_lora_main import shared_correctable_prior_gain as method


def test_correction_requires_one_confident_correct_anchor_and_one_wrong_anchor():
    a = torch.tensor([[4., 0.], [0., 4.], [4., 0.], [0., 4.], [.6, 0.], [4., 0.]])
    b = torch.tensor([[0., 3.], [3., 0.], [2., 0.], [0., 1.], [0., 2.], [1., 1.]])
    margin_a, margin_b = a[:, 0]-a[:, 1], b[:, 0]-b[:, 1]
    assert method.correctable_pairs(a, b, margin_a, margin_b).tolist()==[True, True, False, False, False, False]


def test_priority_sampling_preserves_class_quota_and_caps_duplicate_inserts():
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
    eligible = torch.tensor([False, True, False, False, False, True, True, False, False, False])
    groups = tuple((labels==label).nonzero().flatten() for label in range(3))
    draws = torch.tensor([0]*9+[1]+[4]*15+[8]*10)
    generator = torch.Generator().manual_seed(method.PRIORITY_SEED)
    result, proof = method.prioritize_draws(draws, groups, labels, eligible, generator)
    assert torch.equal(labels[result], labels[draws])
    assert torch.equal(result[eligible[draws]], draws[eligible[draws]])
    edited = result[result!=draws]
    assert eligible[edited].all()
    assert int(torch.bincount(edited).max())<=method.REPEAT_LIMIT
    assert proof['priority_inserts_by_pseudo_class']==[3, 5, 0]
    assert proof['correctable_natural_draws']==1
