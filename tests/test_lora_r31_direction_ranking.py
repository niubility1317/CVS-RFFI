import torch

from experiments.pamf_lora_main.w24_r31_direction_ranking import make_probes, preference_loss, ranked_outputs
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def test_direction_probes_and_candidate_readouts_preserve_dose_and_bypass():
    frame = torch.randn(2, 8192, generator=torch.Generator().manual_seed(42), dtype=torch.complex64)
    base = frame / frame.abs().clamp_min(1e-5)
    active = torch.tensor([True, False])
    old = torch.zeros_like(base)
    origin = old.clone()
    budget = torch.ones(2)
    start = realize_edit(frame.roll(7, -1) * .005, base, old, budget, active)
    teacher = realize_edit(frame.roll(2, -1) * .005, base, old, budget, active)
    inputs = base + .15 * frame.roll(3, -1), base, base, old, budget, active
    probes = make_probes(inputs, origin, start, teacher)
    assert len(probes) == 4
    for pair in probes:
        assert (pair[0] - pair[1])[0].abs().any()
        for correction in pair:
            torch.testing.assert_close(correction.norm(dim=-1), start.norm(dim=-1), atol=3e-6, rtol=1e-4)
            assert not correction[1].abs().any()
    edited = ranked_outputs(inputs, origin, (start, start, teacher * 2., teacher * 3., origin))
    for correction in edited[2:]:
        torch.testing.assert_close(correction.norm(dim=-1), start.norm(dim=-1), atol=3e-6, rtol=1e-4)
        assert not correction[1].abs().any()


def test_preference_minimized_by_true_order_in_both_training_arms():
    reference = torch.ones(2, 8, 432, dtype=torch.complex64) * (.04 + .03j)
    difference = torch.ones(2, 4, 8, 432, dtype=torch.complex64) * (.02 + .015j)
    midpoint = torch.zeros_like(difference)
    for local in (False, True):
        at_reference, _ = preference_loss(reference, reference, difference, midpoint, local=local)
        wrong = (-reference).requires_grad_()
        opposite, agreement = preference_loss(wrong, reference, difference, midpoint, local=local)
        assert opposite.min() > .1 and not agreement.any()
        torch.testing.assert_close(at_reference, torch.zeros_like(at_reference), atol=2e-6, rtol=0.)
        gradient, = torch.autograd.grad(opposite.mean(), wrong)
        assert gradient.isfinite().all() and gradient.abs().any()
