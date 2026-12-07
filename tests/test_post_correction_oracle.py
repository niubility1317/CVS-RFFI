import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main import post_correction_oracle
from test_observation_gain_joint_dose import config


def test_oracle_substitutes_measured_ridge_after_each_actual_correction():
    torch.manual_seed(179)
    recipe = config(source.POST_CORRECTION_PRECISION_RUN, "remaining_noise")
    model = gain.ObservationGainRestorer(recipe["model"]).eval()
    with torch.no_grad():
        model.stage.direction.bias.fill_(.14)
        model.stage.innovation_gain.net[-1].bias.fill_(.2)
        raw = .03 * torch.randn(2, 256, dtype=torch.complex64)
        signal = .72 * raw
        base = model._restore(raw, capture=True)
        first = post_correction_oracle.substitute(model, raw, signal, (1,))
        second = post_correction_oracle.substitute(model, raw, signal, (2,))
        both = post_correction_oracle.substitute(model, raw, signal, (1, 2))
    for check, stages in ((first, (1,)), (second, (2,)), (both, (1, 2))):
        for i, state in enumerate(check.stages, 1):
            if i in stages:
                corrected = state.post_correction.observation
                ratio = (gain.power(corrected - signal) / gain.power(corrected).clamp_min(1e-12)).clamp(0., 1.)
                torch.testing.assert_close(state.solve_weight, (.05 + ratio).reciprocal())
    torch.testing.assert_close(base.stages[0].trajectory[2], second.stages[0].trajectory[2], rtol=0., atol=0.)
    torch.testing.assert_close(base.stages[0].noise, both.stages[0].noise, rtol=0., atol=0.)
    torch.testing.assert_close(base.stages[0].joint_dose, both.stages[0].joint_dose, rtol=0., atol=0.)
    torch.testing.assert_close(base.restored, model(raw), rtol=0., atol=0.)
