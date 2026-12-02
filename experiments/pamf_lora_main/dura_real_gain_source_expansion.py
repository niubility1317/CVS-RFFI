"""Extend the registered source pair cache while preserving its diagnostic holdouts."""

import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor, write
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as registered
from experiments.pamf_lora_main.dura_real_gain_terminal_blend_run import load_pair_cache


def expand_source_order(allowed, domains, cached_rows, prior_per_group, per_group, rng):
    group_count = len(cached_rows) // prior_per_group
    added = per_group - prior_per_group
    if (added <= 0 or len(cached_rows) != group_count * prior_per_group
            or not np.array_equal(domains[cached_rows], np.repeat(np.arange(group_count), prior_per_group))
            or not np.array_equal(np.unique(domains[allowed]), np.arange(group_count))):
        raise ValueError('The expanded source cache must extend each registered legal source group')
    order = np.stack([g * prior_per_group + rng.choice(prior_per_group, prior_per_group, replace=False)
                      for g in range(group_count)])
    fresh = coverage.balanced_rows(allowed, cached_rows, np.empty(0, dtype=allowed.dtype), domains, added, rng)
    return order, fresh


def merge_source_rows(cached, fresh, order, *, reserve):
    selected = cached.index_select(0, order.flatten()).to(fresh.device).unflatten(0, order.shape)
    return torch.cat((selected[:, :-reserve], fresh.unflatten(0, (len(order), -1)), selected[:, -reserve:]),
                     dim=1).flatten(0, 1)


@torch.no_grad()
def expanded_source_pairs(rt, dataset, allowed, teacher, device, rng, *, per_group, reserve, before_render):
    archive = base.upstream(rt)
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES, source_routed_view

    source, legal, _ = archive.joint.window_screen.source_with_spawn_path(rt, dataset)
    allowed = np.asarray(allowed, dtype=np.int64)
    if not np.array_equal(allowed, legal):
        raise ValueError('Expanded rendering must use the fit worker legal source U rows')
    cache, n, old_count, groups = load_pair_cache(rt, dataset, allowed, mmap=True)
    if not 0 < reserve < old_count or teacher is None:
        raise ValueError('The original diagnostic holdout and frozen source teacher are required')
    logits = cache['clean_logits']
    if logits.shape != (n, {'lora': 10, 'wisig': 6}[dataset]) or logits.dtype != torch.float32:
        raise ValueError('Expected aligned registered soft source logits')
    physical = np.asarray(cache['physical_u_rows'], dtype=np.int64)
    domains, names = coverage.source_domains(rt, source)
    _, reserved = archive.parent.cache.previous.fit_and_used(allowed)
    eligible = allowed[~np.isin(allowed, reserved)]
    old_order, fresh = expand_source_order(eligible, domains, physical, old_count, per_group, rng)
    old = tensor(old_order)
    probe = old[:, 0]
    torch.testing.assert_close(teacher(cache['clean'].index_select(0, probe).to(device)),
                               logits.index_select(0, probe).to(device), atol=1.e-5, rtol=1.e-5)
    first = old[0, :2]
    sample, reference = (values.index_select(0, first).to(device) for values in (cache['left'], logits))
    # This is the launcher's real-checkpoint check, before rendering the new packets.
    with torch.enable_grad():
        before_render(sample, reference)

    started = monotonic()
    extra_per_group = fresh.shape[1]
    count = len(SOURCE_SCENES)
    routes = np.concatenate([rng.permutation(np.arange(extra_per_group) % count) for _ in names])
    indices = fresh.ravel()
    source_io = archive.joint.source_io
    packets = source_io.packet_arrays(source, indices, dataset)
    clean = source_io.unit_iq(packets)
    clean_logits = torch.cat([teacher(block) for block in clean.split(32 if dataset == 'lora' else 256)])
    # Spawned children import the current runner before renderer initialization selects the archive.
    sys.path.insert(0, str(Path(rt['release_root']).resolve()))
    if dataset == 'lora':
        origin = Path(rt['project'])/'releases'/f"{registered.RUNS[dataset]}-release"
        left, right = coverage.lora_pairs(dict(rt, release_root=str(origin)), packets, indices, domains[indices],
                                          names, routes, np.full(len(indices), -1), cache['left'])
    else:
        left, right = (
            source_routed_view(Path(rt['project']), source, indices, (routes + 3 * visit) % count,
                               namespace=f'{coverage.NAMESPACE}/{visit}',
                               archive_code=Path(rt['frozen_sources']['G'])/'code', normalize_rms=True)
            for visit in (0, 1)
        )
    rendered = (archive.joint.as_complex(left), archive.joint.as_complex(right), clean)
    views = tuple(merge_source_rows(cache[key], value, old, reserve=reserve)
                  for key, value in zip(('left', 'right', 'clean'), rendered, strict=True))
    references = merge_source_rows(logits, clean_logits, old, reserve=reserve)
    group_offsets = np.arange(groups)[:, None] * per_group
    fit_count = per_group - reserve
    training = group_offsets + np.arange(fit_count)
    holdout = (group_offsets + np.arange(fit_count, per_group)).reshape(-1)
    order = physical[old_order]
    rows = np.concatenate((order[:, :-reserve], fresh, order[:, -reserve:]), axis=1).ravel()
    write(Path(rt['run_root'])/dataset/'source-pair-plan.json',
          dict(status='SOURCE_EXPANSION_READY', dataset=dataset, source_parent=registered.RUNS[dataset],
               source_namespace=coverage.NAMESPACE, groups=list(names), prior_count=n, added=len(indices),
               earlier_source_panel_rows_excluded=len(reserved),
               fit_rows=rows[training].tolist(), diagnostic_rows=rows[holdout].tolist(),
               nominal_scene_order=list(SOURCE_SCENES), additional_rows=indices.tolist(),
               additional_left_scene_indices=routes.tolist(), additional_right_scene_indices=((routes + 3) % count).tolist(),
               target_access=False, source_U_TX_access=False, render_seconds=monotonic()-started))
    print('EXPANDED_LEGAL_SOURCE_PAIRS', dataset, n, len(indices), len(holdout), flush=True)
    return views, references, training, holdout
