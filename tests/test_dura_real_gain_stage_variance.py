import torch

from experiments.pamf_lora_main.dura_real_gain_stage_variance import (
    CalibratedStageRecovery,
    LOG_LIMIT,
    VARIANCE_FACTOR,
    calibration_loss,
    source_variance_target,
)


def test_calibrated_stage_initial_variance_and_positive_bound():
    model = CalibratedStageRecovery(torch.nn.Linear(2, 2), 'posterior')
    rng = torch.Generator().manual_seed(6)
    wave = torch.randn(3, 24, generator=rng, dtype=torch.complex64)
    variance = torch.tensor([.05, .50, 1.25])
    trust = torch.tensor([0., .42, 1.35])[:, None, None]
    arguments = (wave, .8 * wave, .9 * wave, .1 * wave, .3j * wave, variance, .5, trust)
    torch.testing.assert_close(model.solver_variance(*arguments), variance, rtol=0, atol=0)
    for value in (-30., 30.):
        with torch.no_grad():
            model.noise_calibration[-1].bias.fill_(value)
            ratio = model.solver_variance(*arguments) / variance
        assert ratio[0] == 1.
        assert (ratio >= 1. / VARIANCE_FACTOR).all()
        assert (ratio <= VARIANCE_FACTOR).all()


def test_source_likelihood_calibration_keeps_clean_at_the_base_variance():
    residual = torch.full((6, 13), 4.+0j, dtype=torch.complex64)
    variance = torch.ones(6)
    target = source_variance_target(residual, variance, batch=2)
    torch.testing.assert_close(target, torch.tensor([LOG_LIMIT] * 4 + [0.] * 2))
    matched = variance * target.exp()
    torch.testing.assert_close(calibration_loss(matched.repeat(3, 1), variance, target, 2), torch.zeros(()))
    estimate = variance.repeat(3, 1).requires_grad_()
    calibration_loss(estimate, variance, target, 2).backward()
    assert (estimate.grad[:, :4] < 0).all() and (estimate.grad[:, 4:] == 0.).all()
