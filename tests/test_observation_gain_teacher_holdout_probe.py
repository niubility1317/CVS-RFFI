import numpy as np
import torch

from experiments.pamf_lora_main.observation_gain_teacher_holdout_probe import (
    PER_RECEIVER, reader_metrics, score_panel, select_source_pack,
)


def test_holdout_excludes_fit_and_prior_diagnostics_for_each_receiver():
    receivers = np.repeat(np.arange(5), 40)
    ids = np.arange(len(receivers))
    excluded = ids[ids % 4 == 0]
    held, held_receivers = select_source_pack(ids, receivers, excluded)
    assert np.intersect1d(held, excluded).size == 0
    assert len(np.unique(held)) == 5 * PER_RECEIVER
    np.testing.assert_array_equal(np.bincount(held_receivers), np.full(5, PER_RECEIVER))


def test_teacher_metric_pairs_two_observations_without_counting_two_clean_packets():
    clean = torch.tensor([[4., 0.], [0., 4.]])
    guided = torch.stack((clean, clean.flip(-1)), dim=1)
    kl, decisions = reader_metrics(clean, guided)
    torch.testing.assert_close(kl[:, 0], torch.zeros(2), atol=1e-7, rtol=0.)
    assert (kl[:, 1] > 0).all()
    baseline = np.zeros((2, 2), dtype=bool)
    evidence = score_panel(np.asarray(kl.tolist()), np.asarray(decisions.tolist()),
                           np.array([True, False]), baseline, np.array([1, 2]), np.ones(2, dtype=bool))
    assert evidence['all']['packages'] == 2 and evidence['all']['disturbed_views'] == 4
    assert evidence['all']['clean_matches'] == 1 and evidence['all']['disturbed_matches'] == 2
    assert evidence['all']['paired_ci95_pp'] == [50., 50.]
    assert evidence['unqualified']['packages'] == 0
