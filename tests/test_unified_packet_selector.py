import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import unified_packet_selector_screen as trial
from experiments.pamf_lora_main.unified_packet_selector import (
    BASE_FEATURES, SEGMENTED_FEATURES, UnifiedPacketSelector, choose_route, packet_features,
)


class Backbone(torch.nn.Module):
    def forward(self, signal, *, return_branches):
        assert return_branches
        return signal * 1.02, signal * .98, signal * .80


@pytest.mark.parametrize('width', [256, 8192])
def test_selector_uses_one_iq_feature_shape_and_preserves_the_default_input(width):
    iq = torch.randn(2, width, dtype=torch.complex64)
    model = UnifiedPacketSelector(Backbone())
    options = model.options(iq)
    base = packet_features(options)
    segmented = packet_features(options, segmented=True)
    assert base.shape == (2, BASE_FEATURES) and segmented.shape == (2, SEGMENTED_FEATURES)
    torch.testing.assert_close(segmented[:, :BASE_FEATURES], base, atol=0, rtol=0)
    torch.testing.assert_close(model(iq), iq, rtol=0, atol=0)
    torch.testing.assert_close(UnifiedPacketSelector(Backbone(), segmented=True)(iq), iq, rtol=0, atol=0)


def test_selection_utilities_keep_raw_when_the_predicted_improvement_is_small():
    reference = torch.tensor([1, 2])
    predictions = torch.tensor([[1, 2, 1, 1], [0, 2, 1, 2]])
    assert trial.utility(reference, predictions).tolist() == [[-1., 0., 0.], [1., 0., 1.]]
    confidence = torch.tensor([[.5, .1, .6, .7], [.2, .8, .4, .6]])
    torch.testing.assert_close(trial.soft_utility(reference, predictions, confidence),
                               torch.tensor([[-1.16, .04, .08], [1.24, .08, 1.16]]))
    assert choose_route(torch.tensor([[.09, .10, -.1], [.2, .19, -.4]])).tolist() == [0, 1]
    diagnostic = torch.zeros(2, 36), reference, predictions
    measured = trial.evaluate(UnifiedPacketSelector(Backbone()), diagnostic)
    assert measured['selected'] == {'matches': 1, 'recovered': 0, 'lost': 0}
    assert measured['oracle'] == {'matches': 2, 'recovered': 1, 'lost': 0}


def test_selector_panels_exclude_backbone_fit_and_all_previous_research_panels():
    ids = np.arange(2500)
    backbone_fit, first = trial.prior.partition(ids)
    second = trial.prior.fresh_screen(ids, backbone_fit, first)
    third = trial.prior.fresh_screen(ids, backbone_fit, first, second, seed=trial.prior.SEED + 5)
    fit, screen = trial.partition(ids)
    earlier = np.concatenate((trial.prior.prior_diagnostic_ids(ids), backbone_fit, first, second, third))
    previous_gate = np.random.default_rng(2026113163).choice(ids[~np.isin(ids, earlier)], 384, replace=False)
    panel_ids = np.concatenate((earlier, previous_gate, fit, screen))
    assert len(set(panel_ids)) == len(panel_ids)
