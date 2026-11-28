import torch

from experiments.pamf_lora_main.shared_fullfusion_run import restore


def test_preserves_original_expert_input_amplitude():
    raw = torch.tensor([[1 + 1j, 2 - 1j], [3 + 2j, -1 + 3j]], dtype=torch.complex64)
    training_scale = torch.tensor([[3.], [5.]])
    normalized = raw / training_scale

    def physical(y):
        return y, None

    def amplitude_sensitive_gain(y):
        return y * (1 + y.abs().square().mean(-1, keepdim=True))

    def select_real(y, real, physical, action):
        return real

    result, _, _ = restore(normalized, physical, amplitude_sensitive_gain, select_real,
                           gain_input_scale=training_scale)
    torch.testing.assert_close(result * training_scale, amplitude_sensitive_gain(raw))


def test_default_keeps_old_normalized_expert_behavior():
    raw = torch.tensor([[1 + 1j, 2 - 1j]], dtype=torch.complex64)
    def physical(y):
        return y, None
    def nonlinear(y):
        return y * (1 + y.abs().square().mean(-1, keepdim=True))
    result, _, _ = restore(raw, physical, nonlinear, lambda y, real, p, a: real)
    scale = raw.abs().square().mean(-1, keepdim=True).sqrt()
    torch.testing.assert_close(result, nonlinear(raw / scale) * scale)
