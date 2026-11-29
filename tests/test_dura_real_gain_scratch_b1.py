import torch

from experiments.pamf_lora_main.dura_real_gain_scratch_b1 import unique_parameters


def test_unique_parameter_count_excludes_shared_tensors():
    shared = torch.nn.Linear(2, 3)
    one = torch.nn.Sequential(shared)
    two = torch.nn.Sequential(shared, torch.nn.Linear(3, 1))
    assert unique_parameters(one, two) == sum(p.numel() for p in two.parameters())
