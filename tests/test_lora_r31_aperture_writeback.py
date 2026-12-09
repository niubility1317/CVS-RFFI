from types import SimpleNamespace

import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_aperture_writeback import ApertureMetric
from experiments.pamf_lora_main.w24_r31_fixed_dose import redirect_edit
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def metric(device='cpu'):
    aperture = SimpleNamespace(
        indices=torch.tensor([[[0, 1], [1, 2]], [[1023, 1024], [1024, 1025]]], device=device),
        taps=torch.tensor([.75, .5], device=device),
        edges=torch.tensor([[0, 1023], [1024, 2047]], device=device),
    )
    return ApertureMetric(aperture)


def test_aperture_adjoint_accumulates_filter_overlap_and_native_edges():
    operator = metric()
    torch.manual_seed(432)
    signal = torch.randn(3, 2048, dtype=torch.complex64)
    probe = torch.randn(3, 2, 4, dtype=torch.complex64)
    left = (operator(signal).conj() * probe).sum(dim=(-2, -1))
    right = (signal.conj() * operator.adjoint(probe)).sum(-1)
    torch.testing.assert_close(left, right)


def test_w24_metric_improves_both_feasible_projections_and_keeps_clean():
    exercise_projections('cpu')


def exercise_projections(device):
    operator = metric(device)
    torch.manual_seed(432)
    base = torch.randn(2, 2048, dtype=torch.complex64, device=device)
    active = torch.tensor([True, False], device=device)
    old = chirp_shape(.004 * base.roll(3, -1), base)
    radius = torch.tensor([.4, .4], device=device)
    origin = realize_edit(.003 * base.roll(13, -1), base, old, radius, active)
    nominal = realize_edit(.004 * base.roll(17, -1), base, old, radius, active)
    wanted = .02 * base.roll(8, -1)
    wanted[:, [0, 1, 2, 1023, 1024, 1025]] += .25
    inputs = base, base, base, old, radius, active
    for matched in (False, True):
        initial = (redirect_edit(wanted - origin, origin, nominal, base, old, radius, active)
                   if matched else realize_edit(wanted, base, old, radius, active))
        estimate = operator.project(wanted, initial, inputs, nominal, origin, matched=matched)
        assert operator.objective(estimate, wanted)[0] < operator.objective(initial, wanted)[0] - .01
        assert torch.count_nonzero(estimate[1]) == 0
        assert (old + estimate).norm(dim=-1)[0] <= radius[0] + 2e-5
        torch.testing.assert_close(chirp_shape(estimate, base), estimate)
        if matched:
            torch.testing.assert_close((estimate - origin).norm(dim=-1), (nominal - origin).norm(dim=-1))
