from types import SimpleNamespace

import pytest
import torch

from experiments.pamf_lora_main.observation_gain_solver_coordinate_probe import observation_waves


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
