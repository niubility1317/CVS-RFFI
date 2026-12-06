"""The low-memory STAR path preserves both views, gradients and BN banks."""
from copy import deepcopy

import torch

from experiments.pamf_lora_main.native_iq_full8192_adapter import checkpointed_star_encode_view
from experiments.pamf_lora_main.native_iq_full8192_star_b_pl095_lowmem import segmented_encode_view
from experiments.star_pamf_practical.model import Extractor


def test_segmented_star_preserves_outputs_gradients_and_bn_banks():
    torch.set_num_threads(2)
    torch.manual_seed(2702)
    x = torch.randn(2, 2, 2048)
    model = Extractor().eval()
    with torch.no_grad():
        model(x)
    reference, segmented = deepcopy(model).train(), deepcopy(model).train()
    a1 = checkpointed_star_encode_view(reference, x, 'clean')
    a2 = checkpointed_star_encode_view(reference, x, 'sg')
    (a1.square().mean() + a2.square().mean()).backward()
    b1 = segmented_encode_view(segmented, x, 'clean')
    b2 = segmented_encode_view(segmented, x, 'sg')
    (b1.square().mean() + b2.square().mean()).backward()
    torch.testing.assert_close(a1, b1, rtol=0, atol=0)
    torch.testing.assert_close(a2, b2, rtol=0, atol=0)
    for (name, a), (other, b) in zip(reference.named_parameters(), segmented.named_parameters()):
        assert name == other and a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)
    for (name, a), (other, b) in zip(reference.named_buffers(), segmented.named_buffers()):
        assert name == other
        torch.testing.assert_close(a, b, rtol=0, atol=0)
