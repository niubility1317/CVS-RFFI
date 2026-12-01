from collections import Counter

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main.dura_real_gain_cross_channel import CASES
from experiments.pamf_lora_main.dura_real_gain_multifamily_fusion import (
    FAMILIES, MultichannelFusion, source_condition_order,
)


def test_alternate_conditions_are_fixed_and_balanced_per_source_group():
    group = np.repeat([0,1,2],40)
    cases = source_condition_order(group,17)
    assert cases==source_condition_order(group,17)
    assert set(cases)<=set(CASES)
    for i in range(3):
        coverage = Counter(name.split('/')[0] for name in cases[40*i:40*(i+1)])
        assert set(coverage)==set(FAMILIES)
        assert max(coverage.values())-min(coverage.values())==1


@pytest.mark.parametrize('anchor,width', (('real_gain',8192),('posterior',256)))
def test_native_mix_preserves_scale_and_backpropagates_observed_conditional_trust(anchor,width):
    model = MultichannelFusion(torch.nn.Module(),anchor)
    torch.manual_seed(18)
    raw = torch.randn(2,width,dtype=torch.complex64)
    local,restored = 1.3*raw,.4j*raw
    output,trust = model.mix(raw,local,restored,torch.ones(2,1))
    assert output.shape==raw.shape and output.dtype==raw.dtype
    torch.testing.assert_close(trust.sum(1),torch.ones(2))
    torch.testing.assert_close(output,trust[:,0:1]*raw+trust[:,1:2]*local+trust[:,2:3]*restored)
    assert (trust.argmax(1)==(1 if anchor=='real_gain' else 2)).all()
    output.abs().mean().backward()
    assert model.gate['confidence'][-1].weight.grad.abs().sum()>0
