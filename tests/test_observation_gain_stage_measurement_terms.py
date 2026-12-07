import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main import observation_gain_stage_measurement_terms as diagnostic
from test_observation_gain_joint_dose import config


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_same_second_equation_between_direct_disturbance_and_real_gain(length):
    torch.manual_seed(169)
    model = gain.ObservationGainRestorer(config(source.STAGE_MEASUREMENT_RUN, "second_carried")["model"]).eval()
    model.coarse.net[-1].bias.fill_(.3)
    model.stage.prior.bias.fill_(.3)
    model.stage.direction.bias.fill_(.09)
    model.stage.innovation_gain.net[-1].bias.fill_(.2)
    iq = .04 * torch.randn(2, length, dtype=torch.complex64)
    full = model._restore(iq, capture=True, capture_joint=True)
    modes, evidence = diagnostic.readouts(model, iq, None, None)
    waves = dict(zip(diagnostic.MODES, modes, strict=True))
    scale = gain.rms(iq)
    second = full.stages[1]
    eq = second.equation
    raw_innovation = second.trajectory[0] / scale
    for name, (noise, real_gain) in {"learned": (1., 1.), **diagnostic.DOSES}.items():
        adjusted = raw_innovation - noise * second.noise / scale
        adjusted = adjusted - real_gain * second.joint_dose * second.innovation_edit / scale
        observation_rhs = eq.weight * eq.action.adjoint(gain.apply_precision(adjusted, eq.precision))
        expected = full.timing.apply(eq.solve(eq.prior_rhs + observation_rhs) * scale)
        torch.testing.assert_close(waves[name], expected, rtol=3e-5, atol=5e-8)
    torch.testing.assert_close(waves["learned"], full.restored, rtol=0, atol=0)
    torch.testing.assert_close(waves["stage_one"], full.timing.apply(full.stages[0].trajectory[2]), rtol=0, atol=0)
    assert torch.count_nonzero(second.observation_offset) > 0
    assert all(len(values)==len(iq) for values in evidence.values())
    assert all(x > 0. for k in ("normal_rhs_disturbance_rms", "normal_rhs_gain_rms") for x in evidence[k])


def test_interaction_retains_same_packet_pairing():
    hits = {"learned": [1, 1, 1, 0], "second_disturbance_only": [0, 1, 0, 1],
            "second_gain_only": [0, 0, 1, 1], "second_no_local_edits": [0, 0, 1, 1]}
    hits = {k: np.array(values, dtype=bool) for k, values in hits.items()}
    np.testing.assert_array_equal(diagnostic.interaction(hits), np.array([1, 0, 1, -1]))
