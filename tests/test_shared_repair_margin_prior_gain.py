from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import shared_gain_subspace_score as scoring
from experiments.pamf_lora_main import shared_repair_margin_prior_gain as method


def test_paired_margin_repairs_the_weak_view_and_protects_only_a_lost_strong_margin():
    a = torch.tensor([[1., 0.], [0., 2.], [0., 2.]], requires_grad=True)
    b = torch.tensor([[0., 2.], [3., 0.], [0., 3.]], requires_grad=True)
    labels = torch.zeros(3, dtype=torch.long)
    base_a = torch.tensor([4., -2., -2.], requires_grad=True)
    base_b = torch.tensor([-2., 5., 4.], requires_grad=True)
    weights = torch.tensor([1., 1., 0.])
    loss = method.pair_margin_loss(a, b, labels, base_a, base_b, weights)
    loss.backward()
    assert a.grad[0, 0]<0 and b.grad[0, 0]<0 and a.grad[1, 0]<0
    assert not b.grad[1].any() and not a.grad[2].any() and not b.grad[2].any()
    assert base_a.grad is None and base_b.grad is None


def test_cross_both_needs_an_explicit_matching_freeze_before_scoring(tmp_path):
    base = method.base
    panel = replace(method.PANEL, wisig_blind=1)
    base.write(tmp_path/'state.json', dict(status=base.COMPLETE, datasets=list(base.ROWS),
        run_id=panel.run_id, target_truth_read=False, views=list(base.VIEWS)))
    for dataset in base.ROWS:
        folder = tmp_path/dataset
        folder.mkdir()
        count, _, batch = base.row_shape(dataset, panel)
        modes = base.modes(dataset, panel)
        base.write(folder/'frozen.json', dict(status='PREDICTIONS_FROZEN', dataset=dataset,
            count=count, batch=batch, modes=list(modes), views=list(base.VIEWS), controls_from=base.CONTROL,
            target_truth_read=False))
        predictions = {view: np.zeros((len(modes), count), dtype=np.int16) for view in base.VIEWS}
        ids = np.arange(panel.lora_start, panel.lora_start+count)
        np.savez(folder/'predictions.npz', ids=ids, **predictions)
    with pytest.raises(ValueError, match='preregistered test split'):
        scoring.frozen_pair(tmp_path, panel)
    marker = tmp_path/'wisig'/'frozen.json'
    base.write(marker, dict(base.read(marker), wisig_split='cross_both'), exclusive=False)
    assert scoring.frozen_pair(tmp_path, panel)['wisig'][2]['wisig_split']=='cross_both'
