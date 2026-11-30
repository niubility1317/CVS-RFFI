import numpy as np

from experiments.pamf_lora_main.unified_input_restorer_screen import (
    SEED, acceptance, fresh_screen, measurement_screen_ids, partition, probe,
)


def test_source_partitions_are_disjoint_and_skip_the_previous_research_panel():
    ids = np.arange(1000)
    fit, screen = partition(ids)
    previous = np.random.default_rng(probe.SAMPLE_SEED).choice(ids, probe.COUNT, replace=False)
    new_screen = fresh_screen(ids, fit, screen)
    map_screen = fresh_screen(ids, fit, screen, new_screen, seed=SEED + 5)
    assert len(set(fit) | set(screen) | set(previous) | set(new_screen) | set(map_screen)) == 256 + 4 * 128
    assert np.array_equal(screen, partition(ids)[1])


def test_source_acceptance_requires_low_urban_gain_high_preservation_and_clean_preservation():
    def case(recovered=0, lost=0):
        return {'input_anchored/fused': {'all': {'recovered': recovered, 'lost': lost}}}

    passing = {'practical_low_urban': case(5, 2), 'practical_high': case(), 'clean': case(lost=1)}
    assert acceptance(passing)
    assert not acceptance({**passing, 'practical_low_urban': case(4, 2)})
    assert not acceptance({**passing, 'practical_high': case(lost=1)})
    assert not acceptance({**passing, 'clean': case(lost=2)})


def test_measurement_panel_avoids_both_selector_runs():
    ids = np.arange(3000)
    fit, first = partition(ids)
    diag = np.random.default_rng(probe.SAMPLE_SEED).choice(ids, probe.COUNT, replace=False)
    second = fresh_screen(ids, fit, first)
    third = fresh_screen(ids, fit, first, second, seed=SEED + 5)
    prior = np.concatenate((diag, fit, first, second, third))
    unused = ids[~np.isin(ids, prior)]
    gate1 = np.random.default_rng(2026113163).choice(unused, 384, replace=False)
    gate2 = np.random.default_rng(2026113178).choice(unused[~np.isin(unused, gate1)], 896, replace=False)
    new = measurement_screen_ids(ids, fit, first)
    combined = np.concatenate((prior, gate1, gate2, new))
    assert len(set(combined)) == len(combined)
