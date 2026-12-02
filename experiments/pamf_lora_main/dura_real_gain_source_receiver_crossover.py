"""Exchange simulated receiver sessions within each source-only Practical scene."""

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as register
from experiments.pamf_lora_main.w24_native_full_channel import native_full_view


PAIR_NAMESPACE = f'{coverage.NAMESPACE}/1'
HARDWARE_SEEDS = {'lora': 2026120921, 'wisig': 2026120929}


def replay_plan(allowed, used, cached, domains, *, per_session, batch, steps, seed, scenes, lora):
    """Replay the order and second-view scene assignments of the frozen source-pair cache."""
    rng = np.random.default_rng(seed)
    matrix = coverage.balanced_rows(allowed, used, cached, domains, per_session, rng)
    # The original cache builder draws the complete schedule before assigning scenes.
    coverage.balanced_schedule(len(matrix), per_session, steps, batch, rng)
    rows = matrix.ravel()
    groups = domains[rows]
    routes = np.concatenate([rng.permutation(np.arange(per_session) % scenes) for _ in matrix])
    if lora:
        lookup = dict(zip(cached.tolist(), range(len(cached))))
        for index, row in enumerate(rows):
            if row in lookup:
                routes[index] = lookup[row] % scenes
    return rows, groups, (routes + 3) % scenes


def crossed_groups(routes, groups, seed):
    """Permute observed receiver-session IDs within each scene to preserve all marginals."""
    assigned = groups.copy()
    rng = np.random.default_rng(seed)
    for scene in np.unique(routes):
        positions = np.flatnonzero(routes == scene)
        assigned[positions] = rng.permutation(groups[positions])
    return assigned


def render_lora(scene, waves, rows, physical_rx, virtual_rx):
    return np.stack([native_full_view(wave, scene, str(rx), int(row), PAIR_NAMESPACE, fast=True,
                                     hardware_receiver=str(hardware))
                     for wave,row,rx,hardware in zip(waves,rows,physical_rx,virtual_rx,strict=True)])


def render(rt, original, source, rows, scenes, routes, group_names, groups, virtual_groups):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import _render_source_chunk

    dataset = rt['dataset']
    lora = dataset == 'lora'
    group_names = np.asarray(group_names)
    if lora:
        packets = original.joint.source_io.packet_arrays(source, rows, dataset)
        physical = rows
        code = Path(rt['release_root']) / 'code'
    else:
        from experiments.pamf_lora_main.dura_real_gain_fit import WISIG_CACHE

        folder = Path(rt['project']) / 'runs' / WISIG_CACHE / 'cache' / 'train'
        physical = np.load(folder/'physical_ids.npy', mmap_mode='r', allow_pickle=False)[rows]
        packets = source[rows]
        code = Path(rt['frozen_sources']['G']) / 'code'
    output = np.empty(packets.shape,dtype=np.complex64 if lora else np.float32)
    size = 48 if lora else 96
    jobs = []
    sys.path.insert(0,str(Path(rt['release_root']).resolve()))
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_select_channel_code, initargs=(code,)) as pool:
        for index,scene in enumerate(scenes):
            selected = np.flatnonzero(routes == index)
            for i in range(0, len(selected), size):
                pos = selected[i:i+size]
                hardware = group_names[virtual_groups[pos]]
                if lora:
                    future = pool.submit(render_lora,scene,packets[pos],physical[pos],group_names[groups[pos]],hardware)
                else:
                    sessions = [f'{session}:eq1' for session in hardware]
                    future = pool.submit(_render_source_chunk,str(code),scene,PAIR_NAMESPACE,packets[pos],
                                         physical[pos].tolist(),sessions,True)
                jobs.append((pos,future))
        for pos,future in jobs:
            result = future.result()
            if result.shape != packets[pos].shape or not np.isfinite(result).all():
                raise ValueError('Source receiver crossover must retain the registered native view')
            output[pos] = result
    return output


def second_view(original, source, ids, rt, clean, physical_rows, source_groups, loaded_names, proof, *, smoke):
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES

    d = rt['dataset']
    lora = d == 'lora'
    domains, group_names = coverage.source_domains(rt, source)
    allowed = np.asarray(ids)
    cached, used = original.parent.cache.previous.fit_and_used(allowed)
    per_session = proof['source_per_session']
    rows, groups, routes = replay_plan(allowed, used, np.asarray(cached), domains, per_session=per_session,
                                       batch=register.BATCH[d], steps=register.STEPS[d], seed=register.SEEDS[d],
                                       scenes=len(SOURCE_SCENES), lora=lora)
    assigned = crossed_groups(routes, groups, HARDWARE_SEEDS[d])
    selected = np.arange(0,len(rows),per_session)[:len(clean)] if smoke else np.arange(len(rows))
    if (list(group_names) != list(loaded_names) or not np.array_equal(rows[selected], physical_rows)
            or not np.array_equal(groups[selected], source_groups)):
        raise ValueError('The replayed physical source order differs from its clean/left cache')
    inputs = rt, original, source, rows[selected], SOURCE_SCENES, routes[selected], group_names, groups[selected]
    if smoke:
        control = render(*inputs, groups[selected])
        cache = Path(rt['project'])/'runs'/register.RUNS[d]/'legal-source-pairs.pt'
        cached_right = torch.load(cache,map_location='cpu',weights_only=True)['right']
        row = torch.tensor(selected.tolist(),dtype=torch.long)
        torch.testing.assert_close(original.joint.as_complex(control), cached_right.index_select(0,row).to(coverage.base.DEVICE),
                                   rtol=1e-5,atol=3e-6)
        print('ORIGINAL_SECOND_SOURCE_VIEW_REPLAY_PASS',d,len(selected),flush=True)
    changed = int((assigned != groups).sum())
    if changed == 0:
        raise ValueError('Expected crossed source receiver sessions')
    proof['crossed_source_rows'] = changed
    proof['right_source_scene_counts'] = dict(zip(SOURCE_SCENES, np.bincount(routes,minlength=len(SOURCE_SCENES)).tolist()))
    output = render(*inputs, assigned[selected])
    print('CROSSED_SECOND_SOURCE_VIEW',d,len(selected),changed,flush=True)
    return original.joint.as_complex(output)
