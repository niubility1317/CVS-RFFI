import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main import observation_gain_noise_axes as probe


CONFIG = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())


@pytest.mark.parametrize("length", (256, 8192))
def test_each_intervention_keeps_the_other_component_and_handles_zero(length):
    observed = torch.ones((3, length), dtype=torch.complex64)
    learned = observed * torch.tensor([[2.], [1.], [0.]])
    true = observed * torch.tensor([[3j], [0j], [2j]])
    direction, dose = probe.noise_interventions(learned, true)
    torch.testing.assert_close(direction[0], observed[0] * 2j)
    torch.testing.assert_close(dose[0], observed[0] * 3.)
    torch.testing.assert_close(probe.packet_norm(direction), probe.packet_norm(learned))
    torch.testing.assert_close(dose[1:], torch.zeros_like(dose[1:]))
    # An exact zero reference has no direction to substitute; the learned one is carried through.
    torch.testing.assert_close(direction[1], learned[1], rtol=0, atol=0)


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_stage_specific_noise_reaches_the_correct_stages(length):
    model = ObservationGainRestorer(CONFIG["model"]).eval()
    raw = torch.randn((1, length), dtype=torch.complex64)
    first, second = .04 * raw, -.08j * raw
    result = model._restore(raw, known_noise=(first, second), capture=True)
    for stage, target in zip(result.stages, (first, second), strict=True):
        torch.testing.assert_close(stage.noise, target)
    one_noise = model._restore(raw, known_noise=first, capture=True)
    assert not torch.equal(result.restored, one_noise.restored)
    torch.testing.assert_close(result.stages[0].trajectory[-1], one_noise.stages[0].trajectory[-1])
    with pytest.raises(ValueError, match="stage-specific"):
        model._restore(raw, known_noise=(first,))


@torch.no_grad()
def test_clean_axis_aliases_only_and_leaves_solver_config_intact():
    model = ObservationGainRestorer(CONFIG["model"]).eval()
    x = torch.randn(1, 256, dtype=torch.complex64)
    before = model.config.copy()
    outputs, _ = probe.solver_readouts(model, x, torch.zeros_like(x), clean=True)
    for index in (0, 4):
        torch.testing.assert_close(outputs[index], outputs[index+1], atol=0, rtol=0)
        torch.testing.assert_close(outputs[index+2], outputs[index+3], atol=0, rtol=0)
    assert before == model.config


def test_scoring_uses_paired_correctness_and_factorial_interaction():
    n = 10
    truth = np.zeros(n, dtype=np.int16)
    rx = np.repeat(np.arange(5), 2)
    predictions = np.ones((len(probe.VIEWS), len(probe.MODES), n), dtype=np.int16)
    controls = np.ones_like(predictions, shape=(len(probe.VIEWS), len(probe.replay.protocol.original.CONTROLS)
                                              + len(probe.replay.protocol.original.READOUTS), n))
    for setting in probe.SOLVERS:
        for mode, count in (("learned", 2), ("direction", 4), ("dose", 3), ("both", 7)):
            predictions[:, probe.MODES.index(f"{setting}_{mode}"), :count] = 0
    results = probe.source_axis_scores(truth, rx, predictions, controls, CONFIG)
    axis = results[probe.VIEWS[0]]["solver"]["fixed"]
    assert axis["direction_vs_learned"]["repaired"] == 2
    assert axis["dose_vs_learned"]["repaired"] == 1
    assert axis["both_vs_learned"]["repaired"] == 5
    assert axis["direction_by_dose_interaction"]["delta_pp"] == 20.
