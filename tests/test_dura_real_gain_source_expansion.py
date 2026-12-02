import numpy as np
import torch

from experiments.pamf_lora_main.dura_real_gain_source_expansion import expand_source_order, merge_source_rows


def test_expansion_draws_only_new_legal_rows_from_every_group_and_keeps_original_order():
    domains = np.repeat(np.arange(2), 12)
    allowed = np.array([i for i in range(24) if i not in (5, 23)])
    old_rows = np.array([0, 2, 3, 6, 12, 14, 15, 17])
    expected_rng = np.random.default_rng(42)
    expected = np.stack([4 * group + expected_rng.choice(4, 4, replace=False) for group in range(2)])

    old_order, fresh = expand_source_order(allowed, domains, old_rows, 4, 7, np.random.default_rng(42))

    assert np.array_equal(old_order, expected)
    assert fresh.shape == (2, 3)
    assert np.array_equal(domains[fresh], np.repeat(np.arange(2)[:, None], 3, axis=1))
    assert len(np.unique(fresh)) == 6
    assert np.isin(fresh, allowed).all()
    assert not np.isin(fresh, old_rows).any()


def test_cache_rows_leave_the_original_diagnostic_tail_in_each_group():
    cached = torch.arange(8, dtype=torch.float32)[:, None]
    order = torch.tensor([[1, 2, 0, 3], [6, 4, 5, 7]])
    new = torch.tensor([[10.], [11.], [12.], [13.]])

    merged = merge_source_rows(cached, new, order, reserve=2)

    assert merged[:, 0].reshape(2, 6).tolist() == [[1., 2., 10., 11., 0., 3.], [6., 4., 12., 13., 5., 7.]]
