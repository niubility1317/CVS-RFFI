from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import eye
import torch

from experiments.pamf_lora_main import simulator_physical_noise_factorial as probe
from experiments.pamf_lora_main.observation_gain import rms
from experiments.pamf_lora_main.physical_inverse import ReplayAction
from experiments.pamf_lora_main.simulator_joint_restorer import RIDGE_FLOOR, SimulatorJointRestorer


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_observation_subtraction_and_nominal_variance_are_crossed_independently(length):
    torch.manual_seed(171)
    channel = .76 + .19j
    action = ReplayAction(eye(length, format="csr"), np.full(length, channel), np.zeros(length))
    noise = .25 * torch.randn(1, length, dtype=torch.complex64)
    source = .6 * torch.randn_like(noise)
    raw = channel * source + noise
    nominal = torch.full((1, 1), .0625)
    metadata = SimpleNamespace(action=SimpleNamespace(actions=[action]), expected_noise_power=nominal)

    class Baseline:
        def __call__(self, received):
            return received

        def _restore(self, received, **_):
            return SimpleNamespace(restored=received)

    model = SimulatorJointRestorer().eval()
    waves, stats = probe.readouts(Baseline(), raw, noise, metadata, restored=model)
    readouts = dict(zip(probe.MODES, waves, strict=True))
    for name, (subtract_noise, nominal_zero) in probe.CONDITIONS.items():
        received = raw - noise if subtract_noise else raw
        variance = torch.zeros_like(nominal) if nominal_zero else nominal
        ridge = RIDGE_FLOOR + variance / rms(received).square()
        # Diagonal receive action gives the exact regularized inverse in closed form.
        expected = (channel.conjugate() + RIDGE_FLOOR) * received / (abs(channel)**2 + ridge)
        torch.testing.assert_close(readouts[name], expected, atol=1e-6, rtol=1e-5)
        assert stats[f"{name}_ridge"] == pytest.approx(ridge.flatten().tolist())
    zero = torch.zeros_like(nominal)
    clean = SimpleNamespace(action=metadata.action, expected_noise_power=zero)
    waves, _ = probe.readouts(Baseline(), raw, torch.zeros_like(noise), clean, restored=model)
    readouts = dict(zip(probe.MODES, waves, strict=True))
    for name in probe.CONDITIONS:
        torch.testing.assert_close(readouts[name], readouts["physical"], atol=0, rtol=0)


def test_two_factor_interaction_uses_same_packet_outcomes():
    bits = {"physical": [0, 0, 0, 1], "raw_zero_nominal": [0, 1, 0, 1],
            "denoised_nominal": [0, 0, 1, 0], "exact_physical": [1, 1, 1, 0]}
    bits = {key: np.array(val, dtype=bool) for key, val in bits.items()}
    np.testing.assert_array_equal(probe.interaction(bits), np.array([1, 0, 0, 0]))
