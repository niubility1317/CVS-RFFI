from types import SimpleNamespace

import pytest
import torch

from experiments.pamf_wisig_w24.inputs import ShortTraining
from experiments.pamf_repl_view_shuffle.plan import make_plan
from experiments.pamf_wisig_w24.model import joint, extrapolate_pair
from experiments.pamf_wisig_w24.plan import ARMS, RUN, row_id, validate


def inputs(x):
    bank = torch.randn(320, 20, dtype=torch.complex64, generator=torch.Generator().manual_seed(14))
    response = SimpleNamespace(bank_real=bank.real, bank_imag=bank.imag)
    return {arm: ShortTraining(arm, response)(x) for arm in ARMS}


def test_hybrid_changes_only_boundary_residual_changes_only_waveform_and_spectrum():
    x = torch.randn(5, 2, 256)
    data = inputs(x)
    for i, value in enumerate(data['packet']):
        torch.testing.assert_close(data['hybrid'][i], data['public' if i == 3 else 'packet'][i])
        assert torch.equal(value, data['residual'][i]) == (i >= 2)
    assert not torch.equal(data['hybrid'][3], data['packet'][3])


def test_neighbours_cannot_influence_packet_and_no_absolute_oscillator_phase():
    torch.manual_seed(82)
    x = torch.randn(3, 2, 256)
    wave = torch.complex(x[:, 0], x[:, 1])
    rotated = wave * torch.exp(1j * (.75 + .003 * torch.arange(256)))
    a = inputs(x)
    b = inputs(torch.stack((rotated.real, rotated.imag), 1)[:1])
    for arm in ARMS:
        for full, single in zip(a[arm], b[arm]):
            torch.testing.assert_close(full[:1], single, atol=1e-4, rtol=1e-4)
    for parts in inputs(torch.zeros_like(x)).values():
        assert all(t.isfinite().all() for t in parts)
    with pytest.raises(ValueError):
        inputs(x[..., :-1])


def test_real_twenty_sample_period_rejects_steady_component_only_in_residual():
    period = torch.randn(2, 2, 20)
    x = period.repeat(1, 1, 13)[..., :256]
    d = inputs(x)
    assert d['residual'][0].abs().max() < 1e-5 and d['packet'][0].abs().max() > .8
    assert d['packet'][-1].shape == (2, 389)
    torch.testing.assert_close(d['packet'][-1][:, -21:-14], torch.ones(2, 7))


def test_extrapolation_uses_same_legal_pairs_for_both_heads():
    raw, aux = torch.randn(2, 160), torch.randn(2, 160)
    ok = torch.ones(2, dtype=torch.bool)
    rx = torch.tensor([1, 3])
    pair = torch.tensor([1, 0])
    h = joint(raw, aux)
    z = extrapolate_pair(h, rx * 0, ok, rx, pair, ok, .25)
    torch.testing.assert_close(z, h + .25 * (h - h[pair]))
    for v, u in zip(z.w24_pair, (raw, aux)):
        torch.testing.assert_close(v, u + .25 * (u - u[pair]))
    with pytest.raises(ValueError):
        extrapolate_pair(h, rx, ok, rx, pair, ok, .25)


@pytest.mark.parametrize('field', ['truth', 'tests', 'shared_prefix', 'parent_source', 'checkpoint'])
def test_reject_target_and_external_initialization(field):
    row = row_id('packet')
    c = dict(run_id=RUN, row_id=row, w24_input='packet', repl_row=dict(row_id=row),
             model_seed=2026092701, view_comparison=make_plan()['rows'][0])
    with pytest.raises(ValueError, match='scratch|Scratch'):
        validate(dict(c, **{field: 'forbidden'}))
