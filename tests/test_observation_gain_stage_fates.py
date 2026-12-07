import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_stage_fates as fate
from test_observation_gain_paired_innovation import config


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_stage_readouts_replay_each_joint_equation_in_the_frozen_output_frame(length):
    torch.manual_seed(154)
    model = gain.ObservationGainRestorer(config("peer_calibration")["model"]).eval()
    model.coarse.net[-1].bias.fill_(.3)
    model.stage.prior.bias.fill_(.2)
    model.stage.innovation_gain.net[-1].bias.fill_(-.3)
    raw = .027 * torch.randn(3, length, dtype=torch.complex64)
    outputs, metrics = fate.readouts(model, raw, None, None)
    waves = dict(zip(fate.MODES, outputs, strict=True))
    ordinary = model._restore(raw, capture=True)
    assert all(w.shape == raw.shape and w.isfinite().all() for w in waves.values())
    assert all(stage.equation is None for stage in ordinary.stages)
    assert all(len(values) == len(raw) for values in metrics.values())
    torch.testing.assert_close(waves["learned"], ordinary.restored, atol=0, rtol=0)
    torch.testing.assert_close(waves["first_prior_latent"], ordinary.stages[0].trajectory[1])
    torch.testing.assert_close(waves["first_prior"], ordinary.timing.apply(waves["first_prior_latent"]))
    assert not torch.allclose(waves["first_prior_only"], waves["first_observation_only"])
    assert not torch.allclose(waves["first_solved"], waves["first_observation_only"])
    assert not torch.allclose(waves["learned"], waves["second_prior_only"])
    with pytest.raises(ValueError, match="captured active joint solves"):
        model._restore(raw, capture_joint=True)


def test_first_wrong_fates_partition_final_errors_against_the_strong_reference():
    hits = dict(zip(fate.PATH, map(np.asarray, (
        [False, True, True, True, True, False, True],
        [False, False, True, True, True, True, True],
        [True, True, False, True, True, True, False],
        [False, False, False, False, True, True, True],
    )), strict=True))
    control = np.array([True, True, True, True, True, True, False])
    result = fate.packet_fates(hits, control, np.ones(len(control), bool))
    assert result["reference_correct"] == 6
    assert result["missed_reference_correct"] == 4
    assert result["missed_first_wrong"] == dict.fromkeys(fate.PATH, 1)
    assert result["repaired_reference_wrong"] == result["recovered_after_error"] == 1
