import torch

from experiments.pamf_lora_main.shared_jointfailure_latency import component_parameters


def test_shared_modules_are_counted_once_across_nested_closures():
    shared = torch.nn.Linear(3, 2)
    extra = torch.nn.Linear(2, 1)

    def first(x):
        return shared(x)

    def second(x):
        return extra(first(x)) + shared(x).sum()

    result = component_parameters((first, second))
    assert result['unique_parameters'] == 11
    assert result['modules'] == {'Linear': 2}
