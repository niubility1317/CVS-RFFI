import torch

from experiments.pamf_lora_main.w24_r31_joint_moments import JointMoments, analyze, solve, synthesize
from experiments.pamf_lora_main.w24_r31_joint_moments_fit import redraw_difference
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def test_joint_conditioning_recovers_signed_response_and_closes_observation():
    innovation = torch.tensor([[3., -2.]])
    prior = torch.tensor([[.25, .5]])
    identity = torch.eye(2)[None]
    transfer = -.5 * identity
    independent, _ = solve(innovation, prior, identity, .25 * identity, torch.tensor(0.))
    signal, noise = solve(innovation, prior, identity, .25 * identity, transfer)
    torch.testing.assert_close(signal + noise, innovation)
    torch.testing.assert_close(noise, innovation - prior)
    torch.testing.assert_close(signal, prior)
    assert not torch.equal(signal, independent)


def test_block_basis_round_trip_and_redraw_scale():
    generator = torch.Generator().manual_seed(182)
    wave = torch.randn(2, 8, 1024, dtype=torch.complex64, generator=generator)
    blocks, layout = analyze(wave)
    torch.testing.assert_close(synthesize(blocks, layout), wave, atol=2e-6, rtol=2e-6)
    common = wave[0].flatten()
    normalized = torch.stack((common, .5 * common))
    difference = redraw_difference(normalized, torch.tensor([[1.], [2.]]))
    torch.testing.assert_close(difference, torch.zeros_like(difference))


def test_both_variants_close_innovation_and_keep_bypass_and_native_budget():
    generator = torch.Generator().manual_seed(179)
    base, observed, anchor = (torch.randn(2, 8192, dtype=torch.complex64, generator=generator) for _ in range(3))
    old = torch.zeros_like(base)
    radius = torch.tensor([.5, .5])
    active = torch.tensor([True, False])
    origin = realize_edit(anchor * .002, base, old, radius, active)
    nominal = realize_edit(observed * .002, base, old, radius, active)
    readings = []
    for crossed in (False, True):
        torch.manual_seed(179)
        head = JointMoments(crossed=crossed)
        with torch.no_grad():
            outputs, stages, coordinates = head((observed, anchor, base, old, radius, active), nominal, origin)
        torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
        for stage in stages:
            expected = coordinates.analysis(observed - (base + nominal))
            torch.testing.assert_close(stage.signal + stage.noise, expected)
        for output in outputs[1:]:
            assert torch.count_nonzero(output[~active]) == 0
            assert torch.all(output.norm(dim=-1) <= radius + 2e-5)
        for output in outputs[1:3]:
            torch.testing.assert_close((output - origin).norm(dim=-1), (nominal - origin).norm(dim=-1))
        readings.append(outputs)
    for independent, crossed in zip(*readings, strict=True):
        torch.testing.assert_close(independent, crossed, atol=0., rtol=0.)
