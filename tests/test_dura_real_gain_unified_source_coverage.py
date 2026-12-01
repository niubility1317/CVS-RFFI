import numpy as np
import torch

from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import (
    balanced_rows,
    balanced_schedule,
    soft_order_margin,
)


def test_balanced_source_retains_fit_cache_and_excludes_other_source_roles():
    allowed = np.r_[0:6,7:12]
    groups = np.repeat([0,1],6)
    cached = np.array([1,8])
    used = np.r_[cached,[2,10]]
    fit = balanced_rows(allowed,used,cached,groups,4,np.random.default_rng(4))
    assert 1 in fit[0] and set(fit[0]) <= {0,1,3,4,5}
    assert set(fit[1]) == {7,8,9,11}


def test_schedule_visits_each_source_once_and_balances_partial_batches():
    schedule = balanced_schedule(5,8,11,4,np.random.default_rng(3)).flatten()
    assert set(schedule[:40]) == set(range(40))
    for stop in range(5,41,5):
        assert np.unique(schedule[:stop]//8,return_counts=True)[1].tolist() == [stop//5]*5


def test_soft_margin_penalizes_an_inverted_source_decision():
    ref = torch.tensor([[3.,2.,1.],[0.,0.,0.]],requires_grad=True)
    bad = torch.tensor([[1.,3.,2.],[1.,2.,3.]],requires_grad=True)
    torch.testing.assert_close(soft_order_margin(ref,ref),torch.zeros(2))
    loss = soft_order_margin(bad, ref)
    assert loss[0] > 0 and loss[1] == 0
    loss.sum().backward()
    assert ref.grad is None and bad.grad[0,0]<0 and bad.grad[0,1]>0
