"""Long LoRa inputs must reach each method without cropping."""
import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import native_iq_full8192_adapter as full


def test_full_packets_keep_the_last_sample_and_reject_short():
    packets = np.ones((1, 8192), dtype=np.complex64)
    packets[0, -1] = 2 + 3j
    for method in full.METHODS:
        iq = full.iq_tensor(packets, method, "cpu")
        assert iq.shape == (1, 2, 8192)
        assert iq[0, 0, -1] == pytest.approx(2 * iq[0, 0, 0].item())
        assert iq[0, 1, -1] == pytest.approx(3 * iq[0, 0, 0].item())
        assert full.input_for(method, iq) is iq
        with pytest.raises(ValueError):
            full.iq_tensor(np.ones((1, 2, 256), dtype=np.float32), method, "cpu")


def test_star_full_iq_fft_keeps_original_packing_rule():
    iq = torch.zeros(1, 2, 8192)
    iq[0, 0, -1] = 1.
    packed = full.star_encode_iq(iq)
    assert packed.shape == (1, 2, 65536)
    assert packed[0, 0, 8191] == 1.
    assert torch.count_nonzero(packed[:, :, 8192:32768]) == 0
    expected = torch.fft.fft(torch.complex(iq[:, 0], iq[:, 1]), n=16384, norm="ortho")
    torch.testing.assert_close(packed[:, 0, 32768:49152], expected.real)
    torch.testing.assert_close(packed[:, 1, 32768:49152], expected.imag)
    assert torch.count_nonzero(packed[:, :, 49152:]) == 0


def test_ibrff_full_packet_sizes_without_changing_filter_core():
    root = 'E:/type10-7/local_artifacts/rffi_dg_research_20261019/20261019-phase1-ibrff-author-manysig-s2023-r02/release/model_source'
    model = full.build('ibrff', {'ibrff_model_root': root})
    assert model.signal_denoising.complex_weight.shape == (8192, 2)
    assert model.patch_embedding.patch_embed.num_patches == 511
    assert model.patch_embedding.patch_embed.proj.kernel_size == (32,)
    assert model.use_SAF and model.use_FAF


def test_star_checkpoint_preserves_gradients_and_dual_bn_statistics():
    from copy import deepcopy
    from torch import nn
    from experiments.star_pamf_practical.view_bn import install_view_bn, encode_view

    torch.manual_seed(42)
    model = nn.Sequential(nn.Conv1d(2, 4, 3, padding=1), nn.BatchNorm1d(4),
                          nn.ReLU(), nn.Conv1d(4, 4, 3, padding=1), nn.BatchNorm1d(4))
    install_view_bn(model)
    reference = deepcopy(model).train()
    checkpointed = deepcopy(model).train()
    a = torch.randn(3, 2, 128)
    b = torch.randn(3, 2, 128)
    expected = encode_view(reference, a, 'clean').square().mean() + encode_view(reference, b, 'sg').square().mean()
    actual = full.checkpointed_star_encode_view(checkpointed, a, 'clean').square().mean() + full.checkpointed_star_encode_view(checkpointed, b, 'sg').square().mean()
    expected.backward()
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for x, y in zip(reference.parameters(), checkpointed.parameters()):
        torch.testing.assert_close(x.grad, y.grad)
    for x, y in zip(reference.buffers(), checkpointed.buffers()):
        torch.testing.assert_close(x, y)


def test_riei_checkpoint_preserves_gradients_and_bn_statistics():
    from copy import deepcopy
    from torch import nn

    torch.manual_seed(43)
    reference = nn.Sequential(nn.Conv1d(2, 4, 3, padding=1), nn.BatchNorm1d(4),
                              nn.ReLU(), nn.Conv1d(4, 4, 3, padding=1), nn.BatchNorm1d(4)).train()
    tested = deepcopy(reference).train()
    x = torch.randn(3, 2, 128)
    expected = reference(x).square().mean()
    actual = full.checkpointed_encoder_forward(tested, tested.forward, x).square().mean()
    expected.backward()
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for a, b in zip(reference.parameters(), tested.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    for a, b in zip(reference.buffers(), tested.buffers()):
        torch.testing.assert_close(a, b)
