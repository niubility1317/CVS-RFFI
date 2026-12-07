from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective, relative_error, restoration_target
from test_observation_gain_projected_direction import RECIPE


def config(run, arm):
    return source.recipe_for(RECIPE, source.TRIALS[run][arm])


def test_variants_change_only_supervision_and_preserve_the_native_forward():
    base = config(source.PAIRED_INNOVATION_RUN, "peer_calibration")
    guard = config(source.DELIVERED_TRAJECTORY_RUN, "clean_solved")
    early = config(source.DELIVERED_TRAJECTORY_RUN, "clean_solved_early")
    assert guard == {**base, "loss": {**base["loss"], "clean_trajectory_on_solved": True, "early_reconstruction": 0.}}
    assert early == {**guard, "loss": {**guard["loss"], "early_reconstruction": 1.}}
    assert source.readouts(source.DELIVERED_TRAJECTORY_RUN)[-3:] == source.CANONICAL_PRIOR_READOUTS


@pytest.mark.parametrize("length", (256, 8192))
def test_training_reaches_the_first_and_second_delivered_solve_in_the_same_frame(length):
    torch.manual_seed(155)
    cfg = config(source.DELIVERED_TRAJECTORY_RUN, "clean_solved_early")
    model = gain.ObservationGainRestorer(cfg["model"])
    with torch.no_grad():
        model.timing.net[-1].bias.fill_(3.)
        model.coarse.net[-1].bias.fill_(.2)
        model.stage.prior.bias.fill_(.15)
        model.stage.innovation_gain.net[-1].bias.fill_(-.1)
    clean, probe = (torch.randn(2, length, dtype=torch.complex64) for _ in range(2))
    signal = (.87 + .14j) * clean
    noise = .18 * torch.randn(2, 2, length, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.87 + .14j) * probe, probe_adjoint_target=(.87 - .14j) * probe)
    results = []

    def record(*args, **kwargs):
        value = original(*args, **kwargs)
        results.append(value)
        return value

    original = model._restore
    with patch.object(model, "_restore", side_effect=record):
        total, costs = objective(model, batch, cfg["loss"])
    disturbed, identity = results
    assert total.isfinite() and len(results) == 2
    target = restoration_target(clean.repeat_interleave(2, dim=0), batch["causal"].repeat_interleave(2), True)
    early_coarse = disturbed.timing.apply(disturbed.coarse)
    early_first = disturbed.timing.apply(disturbed.stages[0].trajectory[2])
    identity_first = identity.timing.apply(identity.stages[0].trajectory[2])
    torch.testing.assert_close(costs["early_reconstruction"],
                               .25 * relative_error(early_coarse, target) + .75 * relative_error(early_first, target))
    torch.testing.assert_close(costs["clean_trajectory"],
                               .5 * (relative_error(identity_first, clean) +
                                     relative_error(identity.restored, identity_first)))
    assert not torch.allclose(early_first, disturbed.stages[0].trajectory[2])
    for cost, parameters in (
        ("early_reconstruction", (model.coarse.net[-1].bias, model.stage.prior.bias, model.stage.innovation_gain.net[-1].bias)),
        ("clean_trajectory", (model.stage.prior.bias, model.stage.innovation_gain.net[-1].bias)),
    ):
        for grad in torch.autograd.grad(costs[cost], parameters, retain_graph=True):
            assert grad.isfinite().all() and grad.norm() > 0.
    total.backward()
    assert model(batch["observed"][:, 0]).shape == clean.shape
