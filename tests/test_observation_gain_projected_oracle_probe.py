import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import LOCAL_STRUCTURE_RUN, TRIALS, original, read, recipe_for
from experiments.pamf_lora_main.observation_gain_projected_oracle_probe import (
    band_components, fit_bounded_bands, forward_intervention, optimal_scalar, rms_power,
)


def test_bounded_band_fit_recovers_the_feasible_projection_on_native_lengths():
    torch.set_num_threads(2)
    torch.manual_seed(97)
    for length in (256, 8192):
        direction = torch.randn(2, length, dtype=torch.complex64)
        basis = band_components(direction)
        torch.testing.assert_close(basis.sum(0), direction, atol=5e-7, rtol=1e-5)
        coefficients = torch.linspace(-1.4, 1.4, len(basis))
        target = (basis * coefficients[:, None, None]).sum(0)
        initial = optimal_scalar(direction, target)
        bounded = fit_bounded_bands(basis, target, initial)
        torch.testing.assert_close(bounded, coefficients.clamp(-1, 1).expand_as(bounded))
        assert (rms_power((bounded.T[..., None] * basis).sum(0) - target)
                <= rms_power(initial[:, None] * direction - target)).all()


@torch.no_grad()
def test_interventions_preserve_learned_path_and_match_projected_doses():
    cfg = recipe_for(read(original.RECIPE), TRIALS[LOCAL_STRUCTURE_RUN]['local025'])
    model = ObservationGainRestorer(cfg['model']).eval()
    model.stage.direction.bias.copy_(torch.tensor([.15, -.1]))
    for length in (256, 8192):
        observed = torch.randn(2, length, dtype=torch.complex64)
        actual = torch.randn_like(observed) * .2
        learned, stats = forward_intervention(model, observed, actual, 'learned')
        torch.testing.assert_close(learned, model(observed), atol=0., rtol=0.)
        scalar, scalar_stats = forward_intervention(model, observed, actual, 'fit_scalar')
        bands, band_stats = forward_intervention(model, observed, actual, 'fit_bands')
        exact, exact_stats = forward_intervention(model, observed, actual, 'true_noise')
        equal, equal_stats = forward_intervention(model, observed, actual, 'true_direction_equal_rms')
        assert all(x.shape == observed.shape and x.isfinite().all() for x in (scalar, bands, exact, equal))
        assert (band_stats[:, 0, 0] <= scalar_stats[:, 0, 0] + 1e-6).all()
        torch.testing.assert_close(exact, model._restore(observed, known_noise=actual).restored)
        torch.testing.assert_close(exact_stats[..., 0], torch.zeros_like(exact_stats[..., 0]))
        torch.testing.assert_close(equal_stats[:, 0, 1], stats[:, 0, 1])
