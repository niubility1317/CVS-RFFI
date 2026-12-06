import torch

from experiments.pamf_lora_main import observation_gain_gram_validation as probe
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from test_observation_gain_projected_direction import RECIPE


class ExactAction:
    def apply(self, wave):
        return .85 * wave + .2j * wave.conj()


def test_metrics_agree_with_the_auxiliary_loss_including_the_cross_term():
    target = torch.tensor([[[1., .3], [.3, .25]]])
    estimated = target.clone()
    estimated[:, 0, 1] = -.3
    estimated[:, 1, 0] = -.3
    metrics = probe.gram_metrics(estimated, target)[0]
    torch.testing.assert_close(metrics, torch.tensor([0., 0., 1.2, .72]))


def test_measurement_compares_the_same_native_probes_without_altering_predictions():
    torch.manual_seed(427)
    names = probe.MODELS
    models = {name: ObservationGainRestorer(probe.protocol.recipe_for(
        RECIPE, probe.protocol.TRIALS[run][arm])["model"]).eval() for name, (run, arm) in names.items()}
    # All three operators are initialized identically; alternately weighted CG comes after estimation.
    for name in names:
        models[name].load_state_dict(models["r118_adjoint"].state_dict())
    reference, test_probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    oracle = ExactAction()
    observed = oracle.apply(reference) + .13 * torch.randn_like(reference)
    with torch.no_grad():
        original = {name: model(observed) for name, model in models.items()}
        errors = probe.evaluate_batch(models, observed, reference, test_probe, oracle)
        assert errors.shape == (len(models), 2, len(probe.METRICS)) and errors.isfinite().all()
        torch.testing.assert_close(errors, errors[0].expand_as(errors))
        for name, model in models.items():
            torch.testing.assert_close(model(observed), original[name], rtol=0, atol=0)
