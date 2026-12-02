"""Check observation support and the two native interfaces."""

import numpy as np
import pytest
import torch
from torch import nn

from experiments.pamf_lora_main import unified_band_crossvalidation as model
from experiments.pamf_restoration.models import complex_iq, pair


def test_gain_requires_out_of_block_support_and_is_packet_local():
    cross = torch.ones((4, model.BLOCKS, model.BANDS))
    energy = torch.ones_like(cross)
    cross[1, 1:] = 0.
    cross[2] = -.5
    cross[3] = .05 # positive in each fold but below the noise requirement
    variance = torch.ones(4)
    gains = model.crossvalidated_gain(cross, energy, variance)
    torch.testing.assert_close(gains[0], torch.full_like(gains[0], .8))
    assert (gains[1:]==0).all()
    assert torch.equal(gains[0], model.crossvalidated_gain(cross[:1], energy[:1], variance[:1])[0])


class SourceProposal(nn.Module):
    def prepare(self, raw):
        scale = raw.real.new_ones((len(raw), 1))
        phase = scale.to(raw.dtype)
        anchor = 2.*raw
        observed = 3.*raw
        variance = raw.real.new_full((len(raw),), .01)
        return anchor, observed, scale, None, None, phase, None, None, variance, lambda iq: iq

    def recover(self, anchor, observed, *unused):
        return observed


@pytest.mark.parametrize('length,paired',[(8192, False),(256, True)])
def test_native_bounded_update_reduces_observation_residual(length, paired):
    generator = torch.Generator().manual_seed(1)
    iq = torch.randn((2, length), dtype=torch.complex64, generator=generator)
    inputs = pair(iq) if paired else iq
    network = model.CrossvalidatedMAP(SourceProposal())
    output = network(inputs)
    assert output.shape==inputs.shape and output.dtype==inputs.dtype
    restored = complex_iq(output) if paired else output
    assert ((restored-3.*iq).abs().square().sum(-1)<iq.abs().square().sum(-1)).all()
    assert ((restored-2.*iq).abs().square().sum(-1)<=iq.abs().square().sum(-1)).all()
    torch.testing.assert_close(network(inputs[1:]), output[1:])


def test_fallback_is_exact_when_filtering_cannot_explain_observation(monkeypatch):
    anchor = torch.ones((2, 256), dtype=torch.complex64)
    scale = torch.ones(2, 1)
    phase = scale.to(anchor.dtype)
    variance = torch.ones(2)
    monkeypatch.setattr(model, 'crossvalidated_gain',
                        lambda cross, *_: cross[:, :1].new_ones((len(anchor), 1, model.BANDS)))
    result = model.supported_correction(anchor, 2.*anchor, anchor, scale, phase, variance, lambda iq: iq)
    assert torch.equal(result, anchor)


def test_nonfinite_proposal_does_not_silently_fall_back():
    anchor = torch.ones((1, 256), dtype=torch.complex64)
    scale = torch.ones(1, 1)
    with pytest.raises(FloatingPointError, match='variance or predicted observation'):
        model.supported_correction(anchor, anchor*torch.nan, 2.*anchor, scale, scale.to(anchor.dtype),
                                   torch.ones(1), lambda iq: iq)


def test_archive_demands_registered_blind_order_and_four_controls(tmp_path, monkeypatch):
    root = tmp_path/'runs'/model.previous.RUN
    dataset = root/'wisig'
    member = dataset/model.PANEL.wisig_split
    member.mkdir(parents=True)
    count = 5
    monkeypatch.setattr(model.formal, 'SPLITS', {model.PANEL.wisig_split:count})
    model.write(root/'state.json', dict(run_id=model.previous.RUN, status='ALL_FORMAL_PREDICTIONS_FROZEN',
                                       source_steps=4800, target_truth_read=False))
    model.write(dataset/'complete.json', dict(status='PREDICTIONS_FROZEN', candidate=model.previous.RUN,
                truth_read=False, views=list(model.formal.VIEWS), modes=list(model.formal.modes_for('wisig'))))
    np.save(member/'ids.npy', np.array(['d','b','e','a','c']))
    values = (np.arange(25).reshape(5,5)%6).astype(np.int16)
    for view in model.base.VIEWS:
        np.save(member/(view+'.npy'), values)
    ids = np.array(['a','e','d'])
    indices = [3,2,0]
    prior = {view:values[:, indices].copy() for view in model.base.VIEWS}
    monkeypatch.setattr(model.blind, 'frozen_pair', lambda *_: {'wisig':(ids, prior, {})})
    _, keys, result = model.archived_classwise(tmp_path, 'wisig')
    np.testing.assert_array_equal(keys, ids)
    np.testing.assert_array_equal(result[model.UNRESTRICTED]['clean'], values[-1, indices])
    prior['clean'][0, 0] = -1
    with pytest.raises(ValueError, match='exact development controls'):
        model.archived_classwise(tmp_path, 'wisig')
