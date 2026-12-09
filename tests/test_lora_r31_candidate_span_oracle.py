"""Check correction-span indexing and fixed-dose fit at a budget boundary."""

import torch

from experiments.pamf_lora_main.w24_r31_candidate_span_oracle import build_span, fit_span


def test_packet_span_contains_each_proposed_wave_and_chirp_can_rotate_it():
    first = torch.zeros(1, 8192, dtype=torch.complex64)
    first[0, 0] = 2.
    first[0, 1024] = 1.
    second = first.clone()
    second[0, 5] = 3.
    second[0, 1028] = 4.
    third = first.clone()
    third[0, 8] = 3j

    packet = build_span(first, (second, third), by_chirp=False)
    chirp = build_span(first, (second, third), by_chirp=True)
    for point in (first, second, third):
        torch.testing.assert_close(packet.project(point), point, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(chirp.project(1j * point), 1j * point, rtol=1e-5, atol=1e-6)
    assert packet.ranks().item() == 3
    assert chirp.ranks().item() == 10


def test_best_alignment_on_collinear_cap_counts_center_outside_the_span():
    nominal = torch.tensor([[-1., 0., 0.]], dtype=torch.complex64)
    candidate = torch.tensor([[-1., 1., 0.]], dtype=torch.complex64)
    center = torch.tensor([[2., 0., .5]], dtype=torch.complex64)
    desired = torch.tensor([[4., 0., 1.]], dtype=torch.complex64)
    radius = torch.tensor([1.7], dtype=torch.float64)
    span = build_span(nominal, (candidate,), by_chirp=False)
    result = fit_span(span, desired, nominal, center, radius)
    assert result.dtype == nominal.dtype
    torch.testing.assert_close(result.norm(dim=-1), nominal.norm(dim=-1))
    torch.testing.assert_close((center + result).norm(dim=-1), radius, check_dtype=False)
    torch.testing.assert_close(span.project(result), result)
    torch.testing.assert_close(result[0, 0].real, torch.tensor(-.59), atol=1e-6, rtol=1e-6)
