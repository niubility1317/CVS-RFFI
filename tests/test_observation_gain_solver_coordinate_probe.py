from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain_solver_coordinate_probe as probe
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from test_observation_gain_projected_direction import RECIPE

observation_waves = probe.observation_waves


class Shift:
    def apply(self, value):
        return value.roll(2, -1)


class Model:
    config = {"observation_frame": True}

    def __init__(self):
        self.raw = torch.arange(8).to(torch.complex64)[None, :]

    def _restore(self, raw, capture):
        assert capture
        assert torch.equal(raw, self.raw)
        stage = lambda offset: SimpleNamespace(trajectory=(raw + offset, raw + offset + 1, raw + offset + 2))
        return SimpleNamespace(restored=raw + 9, stages=(stage(0), stage(3)))

    def timing(self, normalized):
        assert torch.allclose(normalized.abs().square().mean().sqrt(), torch.tensor(1.0))
        return Shift()


def test_each_solver_stage_is_read_in_same_output_frame():
    model = Model()
    final, prior1, solved1, prior2 = observation_waves(model, model.raw)
    assert torch.equal(final, model.raw + 9)
    assert torch.equal(prior1, (model.raw + 1).roll(2, -1))
    assert torch.equal(solved1, (model.raw + 2).roll(2, -1))
    assert torch.equal(prior2, (model.raw + 4).roll(2, -1))


def test_mismatched_final_frame_is_rejected():
    model = Model()
    model.config = {"observation_frame": False}
    with pytest.raises(ValueError, match="observation-frame"):
        observation_waves(model, model.raw)



@torch.no_grad()
def test_attribution_keeps_actual_hard_frame_and_reruns_second_stage_after_first_skip():
    torch.manual_seed(129)
    plan = probe.diagnostic(probe.ATTRIBUTION_RUN)
    cfg = probe.protocol.recipe_for(RECIPE, probe.protocol.TRIALS[plan.parent]["context_blind"])
    model = ObservationGainRestorer(cfg["model"]).eval()
    model.timing.net[-1].bias.fill_(5.)
    model.stage.prior.bias.fill_(.25)
    raw = torch.randn(2, 256, dtype=torch.complex64)
    old = model._restore(raw, capture=True)
    waves = dict(zip(probe.ATTRIBUTION_MODES, probe.attribution_waves(model, raw), strict=True))
    first, second = old.stages
    torch.testing.assert_close(waves["final"], old.restored, rtol=0, atol=0)
    torch.testing.assert_close(waves["coarse"], old.timing.apply(old.coarse), rtol=0, atol=0)
    torch.testing.assert_close(waves["stage1_prior"], old.timing.apply(first.trajectory[1]), rtol=0, atol=0)
    torch.testing.assert_close(waves["second_half_step"],
                               old.timing.apply(torch.lerp(second.trajectory[1], second.trajectory[2], .5)),
                               rtol=0, atol=0)
    assert not torch.allclose(waves["first_solve_off"], waves["stage2_prior"])
    assert not torch.allclose(waves["first_solve_off"], waves["final"])
    torch.testing.assert_close(model(raw), old.restored, rtol=0, atol=0)


def test_stage_attribution_counts_distinct_first_losses_and_respects_paired_views():
    truth = np.zeros(5, dtype=np.int64)
    rx = np.array(["a", "a", "a", "b", "b"])
    decisions = np.ones((3, len(probe.ATTRIBUTION_MODES), 5), dtype=np.int16)
    for mode, correct in {
        "raw": [0, 1, 2, 4],
        "coarse": [1, 2, 4],
        "stage1_prior": [0, 2, 4],
        "stage1_solved": [0, 1, 4],
        "stage2_prior": [0, 1, 2],
        "final": [3],
        "first_solve_off": [0, 1, 2, 3],
        "second_half_step": [3, 4],
    }.items():
        decisions[:, probe.ATTRIBUTION_MODES.index(mode), correct] = 0
    result = probe.attribution_scores(truth, decisions, rx, np.array([[0, 1, 2, 3, 4]]))
    clean = result["clean"]
    assert clean["first_loss_for_raw_correct_final_wrong"] == {
        "coarse": 1, "first_prior": 1, "first_solve": 1, "second_prior": 1, "second_solve": 0}
    assert clean["contrasts"]["first_solve_off"]["repaired"] == 3
    assert clean["contrasts"]["final_vs_raw"]["harmed"] == 4
    assert result["hard"]["rx"]["a"]["n"] == 6
    assert result["hard"]["contrasts"]["first_solve_off"]["repaired"] == 6
