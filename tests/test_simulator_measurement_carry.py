from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import eye
import torch

from experiments.pamf_lora_main import observation_gain as gain, simulator_measurement_carry as carry_probe
from experiments.pamf_lora_main.physical_inverse import ReplayAction
from experiments.pamf_lora_main.simulator_joint_restorer import (
    SimulatorAction, SimulatorJointRestorer, SimulatorObservation,
)


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_same_first_solve_and_local_second_disturbance(length):
    torch.manual_seed(167)
    model = SimulatorJointRestorer().eval()
    model.disturbance.net[-1].bias.fill_(.2)
    model.real_gain.net[-1].bias.fill_(.5)
    source = .6 * torch.randn(1, length, dtype=torch.complex64)
    identity = eye(length, format="csr")
    action = SimulatorAction.pack([ReplayAction(identity, np.full(length, .71 + .13j),
                                                 np.full(length, .04j))], source.device)
    noise = .31 * torch.randn_like(source)
    received = action.apply(source) + noise
    info = SimulatorObservation(action, torch.full((1, 1), .09))
    start = model.physical_start(received, info)
    legacy = model.restore_from_start(start, first_stage_disturbance=noise)
    metadata = SimpleNamespace(action=SimpleNamespace(actions=[
        ReplayAction(identity, np.full(length, .71 + .13j), np.full(length, .04j)),
    ]), expected_noise_power=info.expected_noise_power)

    class Direct:
        def __call__(self, raw):
            return raw

        def _restore(self, raw, **_):
            return SimpleNamespace(restored=raw)

    with patch.object(model, "solve_stage", wraps=model.solve_stage) as solve:
        waves, stats = carry_probe.readouts(Direct(), received, noise, metadata, restored=model)
    first, *continuations = solve.call_args_list
    assert first.kwargs["injected_disturbance"] is noise
    assert len(continuations) == 5
    assert all("injected_disturbance" not in call.kwargs for call in continuations)
    assert all(call.args[1] is continuations[0].args[1] for call in continuations)
    for name, expected in (("oracle_exact_first", legacy.stages[0].waveform),
                           ("oracle_exact_then_learned", legacy.waveform)):
        torch.testing.assert_close(waves[carry_probe.MODES.index(name)], expected, rtol=0, atol=0)

    for name, (carry, incremental) in carry_probe.CONDITIONS.items():
        input_wave = received - noise if carry else received
        innovation = input_wave - action.apply(legacy.stages[0].waveform)
        expected = (innovation.abs().square().mean(-1).sqrt() / gain.rms(received).flatten()).tolist()
        assert stats[f"{name}_innovation_rms"] == pytest.approx(expected, abs=1e-6)
        disturbance, = stats[f"{name}_disturbance_rms"]
        if incremental:
            assert 0. < disturbance <= expected[0]
        else:
            assert disturbance == 0. and stats[f"{name}_gain_rms"] == [0.]
