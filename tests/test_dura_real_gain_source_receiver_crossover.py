import numpy as np

from experiments.pamf_lora_main.dura_real_gain_source_receiver_crossover import crossed_groups, replay_plan


def test_hardware_permutation_preserves_scene_marginal_and_changes_association():
    group = np.repeat(np.arange(5), 48)
    scene = np.tile(np.arange(48) % 6, 5)
    crossed = crossed_groups(scene, group, 172)
    assert np.array_equal(crossed,crossed_groups(scene,group,172))
    for condition in range(6):
        selected = scene == condition
        np.testing.assert_array_equal(np.bincount(crossed[selected]),np.bincount(group[selected]))
    assert (crossed != group).sum() > len(group)//2


def test_replay_matches_existing_builder_and_uses_cached_lora_scenes():
    from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as original

    allowed = np.arange(48)
    domains = np.repeat(np.arange(3),16)
    cached = np.asarray([1,7,30,17,42])
    steps, batch, per_session, seed, scenes = 12, 4, 8, 776, 6
    rng = np.random.default_rng(seed)
    expected_rows = original.balanced_rows(allowed,cached,cached,domains,per_session,rng).ravel()
    original.balanced_schedule(3,per_session,steps,batch,rng)
    expected_routes = np.empty(len(expected_rows),dtype=np.int64)
    for group in range(3):
        selected = np.flatnonzero(domains[expected_rows] == group)
        expected_routes[selected] = rng.permutation(np.arange(len(selected))%scenes)
    for order,index in enumerate(cached):
        expected_routes[expected_rows==index] = order%scenes
    rows, groups, routes = replay_plan(allowed,cached,cached,domains,per_session=per_session,batch=batch,
                                        steps=steps,seed=seed,scenes=scenes,lora=True)
    np.testing.assert_array_equal(rows,expected_rows)
    np.testing.assert_array_equal(groups,domains[expected_rows])
    np.testing.assert_array_equal(routes,(expected_routes+3)%scenes)
