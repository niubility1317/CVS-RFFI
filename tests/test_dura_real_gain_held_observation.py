import torch

from experiments.pamf_lora_main.dura_real_gain_held_observation import (
    HOLDOUT_PERIOD,
    MAX_DOSE,
    masked_observations,
    positive_agreement,
    supported_dose,
)


def test_each_masked_input_is_independent_of_its_own_held_samples():
    rng = torch.Generator().manual_seed(7)
    observed = torch.randn(2, 256, generator=rng, dtype=torch.complex64)
    original, held = masked_observations(observed)
    assert not (held[0] & held[1]).any() and (held.sum(1) == 256 // HOLDOUT_PERIOD).all()
    for fold, mask in enumerate(held):
        changed = observed + 88j * mask[None]
        masked, _ = masked_observations(changed)
        torch.testing.assert_close(masked[fold], original[fold], atol=0, rtol=0)
        assert not torch.equal(masked[1 - fold], original[1 - fold])


def test_dose_requires_support_on_both_folds_and_ignores_unheld_residual():
    observed = torch.ones(2, 64, dtype=torch.complex64)
    _, held = masked_observations(observed)
    direction = torch.ones(2, 2, 64, dtype=torch.complex64)
    residual = torch.where(held[:, None], direction, -999. * direction)
    residual[0, 0, held[0]] = -1.
    dose = supported_dose(residual, direction, held)
    torch.testing.assert_close(dose, torch.tensor([0., MAX_DOSE]))


def test_masked_direction_must_agree_with_full_direction():
    full = torch.ones(2, 64, dtype=torch.complex64)
    views = full.repeat(2, 1, 1)
    views[1, 0] = 1j * full[0]
    torch.testing.assert_close(positive_agreement(full, views), torch.tensor([0., 1.]))
