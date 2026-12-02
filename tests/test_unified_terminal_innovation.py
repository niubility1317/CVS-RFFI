import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import unified_terminal_innovation as method
from experiments.pamf_restoration.models import complex_iq, pair


def test_band_projection_removes_only_the_shared_real_component():
    rng = torch.Generator().manual_seed(101)
    direction = torch.randn(2, 3, 64, generator=rng, dtype=torch.complex64)
    direction[1] = 0.
    measured = torch.randn(2, 3, 64, generator=rng, dtype=torch.complex64)
    complement = method.complementary_spectrum(measured, direction)
    products = (complement*direction.conj()).real.unflatten(-1, (method.BANDS, -1))
    torch.testing.assert_close(products.sum((1, 3)), torch.zeros(2, method.BANDS), atol=2e-6, rtol=0.)
    torch.testing.assert_close(complement[1], measured[1])
    assert complement[0].abs().square().sum()<measured[0].abs().square().sum()
    assert torch.equal(method.complementary_spectrum(measured[:1], direction[:1]), complement[:1])


def fixture(width, seed=5):
    rng = torch.Generator().manual_seed(seed)
    raw = torch.randn(2, width, generator=rng, dtype=torch.complex64)
    r17 = method.terminal.r17
    reference = nn.Conv1d(9, 2, 1)
    reference.weight.data.zero_()
    reference.bias.data.zero_()
    action = Action(torch.ones(2,1,dtype=raw.dtype), torch.ones_like(raw), torch.zeros_like(raw))
    coarse, middle, real = .3*raw, .6*raw, .9*raw
    variance = torch.full((2,), .15)
    scale = torch.ones(2, 1)
    proposal = r17.prior(reference, raw, coarse, middle, variance, action)
    original = r17.solve(raw, middle, proposal, variance, action)

    def prepare(signal, *, include_terminal_prior):
        assert include_terminal_prior
        return real, signal, scale, coarse, middle, proposal, original, real, variance, action

    return raw, real, prepare, method.TerminalInnovationGain(reference)


@pytest.mark.parametrize("width,paired", [(8192,False), (256,True)])
def test_real_native_lengths_preserve_anchor_at_initialization(width, paired):
    raw, anchor, prepare, update = fixture(width)
    model = method.NativeTerminalInnovation(prepare, update)
    actual = model(pair(raw) if paired else raw)
    expected = pair(anchor) if paired else anchor
    assert actual.dtype==expected.dtype
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    with pytest.raises(ValueError, match='Expected native'):
        model(torch.zeros(2, 2, 128))


def test_orthogonal_direction_can_change_the_actual_solve_and_get_gradient():
    raw, anchor, basic_prepare, update = fixture(256)
    # A second waveform, unrelated to the received realization, avoids parallel fixture directions.
    def prepare(wave, **kwargs):
        fields = list(basic_prepare(wave, **kwargs))
        fields[-3] = fields[-3].roll(1, dims=-1)
        return tuple(fields)

    ortho = method.encode(raw, prepare)[-2]
    assert torch.count_nonzero(ortho)>0
    assert (ortho.abs().square().mean((1,2)).sqrt()<=.501*method.packet_scale(raw).flatten()).all()
    update.gain[-1].bias.data[1] = .25
    model = method.NativeTerminalInnovation(prepare, update)
    ablated, output = (complex_iq(value) for value in model(pair(raw), include_diagnostic=True))
    torch.testing.assert_close(ablated, anchor, rtol=2e-6, atol=2e-6)
    assert not torch.allclose(output, ablated)
    assert ((output-anchor).abs().square().mean(-1).sqrt()<=.251*method.packet_scale(anchor).flatten()).all()
    (output-anchor).abs().square().mean().backward()
    grad = update.gain[-1].bias.grad[1]
    assert torch.isfinite(grad) and grad.abs()>0.


def test_false_clean_anchor_is_guided_by_clean_pseudo_label():
    teacher = torch.tensor([[7.,-4.]])
    anchor = -teacher
    label = torch.tensor([0])
    known = quiet = torch.tensor([True])
    margin = torch.tensor([-11.])
    good = method.decision_objective(teacher, teacher, anchor, label, known, margin, quiet)
    bad = method.decision_objective(anchor, teacher, anchor, label, known, margin, quiet)
    assert good<bad


def test_cpu_scorer_rejects_truth_before_both_views_are_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    method.write(tmp_path/'state.json', dict(status='RUNNING'))
    with pytest.raises(ValueError, match='Both blind matrices'):
        method.score(tmp_path,'lora',tmp_path/'truth',tmp_path/'output')
    assert not (tmp_path/'output').exists()
