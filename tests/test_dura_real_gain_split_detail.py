from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from experiments.pamf_lora_main import dura_real_gain_split_detail as split
from experiments.pamf_lora_main import dura_real_gain_split_detail_run as run


class FixedEdit(nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(gain))

    def forward(self, features, anchor):
        return anchor * self.gain


def test_low_unmodified_envelope_uses_clean_head_and_separate_bounds():
    model = SimpleNamespace(detail=FixedEdit(-.5), practical=FixedEdit(.5))
    anchor = torch.ones(3, 256, dtype=torch.complex64)
    envelope = torch.tensor([[split.CLEAN_LIMIT], [.05], [split.CLEAN_LIMIT]])
    factor = torch.ones_like(anchor[:, :1])
    output = split.SplitDetailRecovery.correct(model, None, anchor, factor, envelope)
    target = torch.tensor([1.-split.CLEAN_LIMIT, 1.+split.PRACTICAL_LIMIT, 1.-split.CLEAN_LIMIT])
    torch.testing.assert_close(output.real[:, 0], target)


def test_source_losses_optimize_both_heads_with_native_paired_shapes():
    torch.manual_seed(43)
    model = SimpleNamespace(detail=FixedEdit(.01), practical=FixedEdit(.02))
    target = torch.randn(3, 256, dtype=torch.complex64)
    anchors = torch.stack((.8 * target, .9 * target, .95 * target))
    bank = torch.zeros(3, 3, 11, 256), anchors, torch.ones(3, 3, 1, dtype=torch.complex64)
    losses = run.source_step(model, bank, target, torch.tensor([2, 0]))
    assert losses.shape == (2,) and losses.isfinite().all()
    assert model.detail.gain.grad < 0 and model.practical.gain.grad < 0


def test_n210_panel_excludes_both_recorded_panels(tmp_path, monkeypatch):
    first = tmp_path / 'runs' / run.LORA_EXCLUSION
    first.parent.mkdir(parents=True)
    np.save(first, np.arange(480, dtype=np.int64))
    previous = list(range(480, 1080))
    monkeypatch.setattr(run.prior.screens, 'panel', lambda rt: dict(blind_order_indices=previous))
    rt = {'dataset': 'lora', 'project': str(tmp_path)}
    result = run.panel(rt)
    assert result == run.panel(rt)
    rows = result['blind_order_indices']
    assert len(set(rows)) == len(rows) == 600 and min(rows) >= 1080 and max(rows) < 2000
    assert result['listed_excluded_count'] == 1080
    assert result['historic_exposure'] and result['historical_receiver_fully_screened']
    np.save(first, np.array([1000]*480, dtype=np.int64))
    with pytest.raises(ValueError, match='unique original blinded positions'):
        run.panel(rt)
