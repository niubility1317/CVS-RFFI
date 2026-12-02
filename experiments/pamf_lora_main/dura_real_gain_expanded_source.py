"""Add balanced source U packets with the existing native Practical renderers."""

from pathlib import Path
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint as cache_io
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as registered


WISIG_NAMESPACE = 'native-dura-expanded-source-v1'
MULTIPLIER = 2


def additional_rows(allowed, old, domains, groups, size, generator):
    remaining = allowed[~np.isin(allowed, old)]
    rows = []
    for group in range(groups):
        eligible = remaining[domains[remaining] == group]
        if len(eligible) < size:
            raise ValueError('Insufficient registered source U capacity in one session')
        rows.append(generator.choice(eligible, size, replace=False))
    return np.stack(rows)


def assigned_routes(groups, size, count, generator):
    balanced = np.arange(size) % count
    return np.stack([generator.permutation(balanced) for _ in range(groups)]).reshape(-1)


@torch.no_grad()
def expanded_pairs(rt, archive, source, ids, proof, *, smoke):
    # Archive binding has already happened, so the renderer imports the correct upstream.
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES, source_routed_view

    dataset = rt['dataset']
    groups = registered.SESSION_COUNTS[dataset]
    old_per = registered.PER_SESSION[dataset]
    established = dict(source_U=old_per * groups, source_per_session=old_per, source_sessions=groups)
    _, original, previously_used, _ = cache_io.checked_pair_cache(rt, ids, established, memory_map=True)
    eligible = np.asarray(ids, dtype=np.int64)
    domains, names = coverage.source_domains(rt, source)
    if (len(names) != groups or not np.isin(domains[eligible], np.arange(groups)).all()
            or not np.array_equal(domains[previously_used], np.repeat(np.arange(groups), old_per))
            or proof['source_per_session'] != MULTIPLIER * old_per):
        raise ValueError('Expanded source must preserve the verified role and session order')
    generator = np.random.default_rng(proof['seed'])
    rows = additional_rows(eligible, previously_used, domains, groups, old_per, generator)
    routes = assigned_routes(groups, old_per, len(SOURCE_SCENES), generator)
    if smoke:
        rows = rows[:3, :1]
        routes = routes.reshape(groups, old_per)[:3, 0]
    indices = rows.reshape(-1)
    source_io = archive.joint.source_io
    packets = source_io.packet_arrays(source, indices, dataset)
    clean = source_io.unit_iq(packets).cpu()
    sys.path.insert(0, str(Path(rt['release_root']).resolve()))
    if dataset == 'lora':
        left, right = coverage.lora_pairs(rt, packets, indices, domains[indices], names, routes,
                                          np.full(len(indices), -1, dtype=np.int64),
                                          torch.empty((0, 8192), dtype=torch.complex64))
    else:
        project = Path(rt['project'])
        channel_code = Path(rt['frozen_sources']['G']) / 'code'
        left, right = (source_routed_view(project, source, indices, (routes + 3 * visit) % len(SOURCE_SCENES),
                                        namespace=f'{WISIG_NAMESPACE}/{visit}', archive_code=channel_code,
                                        normalize_rms=True) for visit in (0, 1))
    fresh = (clean, *(archive.joint.as_complex(x).cpu() for x in (left, right)))
    expected_width = 8192 if dataset == 'lora' else 256
    if any(x.shape != (len(indices), expected_width) or x.dtype != torch.complex64 or not bool(x.isfinite().all())
           for x in fresh):
        raise ValueError('Fresh Practical pairs must preserve the native data contract')
    if smoke:
        print('EXPANDED_SOURCE_FRESH_REAL_PAIRS_PASS', dataset, len(indices), flush=True)
        return fresh
    root = Path(rt['run_root'])
    stats = dict(status='FROZEN_SOURCE_U_PAIR_EXTENSION', dataset=dataset, original_cache=registered.RUNS[dataset],
                 source_U_total=MULTIPLIER * len(indices), source_U_added=len(indices), source_sessions=groups,
                 added_per_session=old_per, seed=proof['seed'], source_labels_read=False,
                 source_v_read=False, target_read=False, recognizer_read=False,
                 new_left_scenes=dict(zip(SOURCE_SCENES, np.bincount(routes, minlength=len(SOURCE_SCENES)).tolist(), strict=True)),
                 new_right_scenes=dict(zip(SOURCE_SCENES, np.bincount((routes + 3) % len(SOURCE_SCENES),
                                                                      minlength=len(SOURCE_SCENES)).tolist(), strict=True)))
    with (root / 'new-source-pairs.pt').open('xb') as file:
        torch.save(dict(physical_u_rows=indices.tolist(), source_group_rows=domains[indices].tolist(),
                        clean=fresh[0], left=fresh[1], right=fresh[2]), file)
    write(root / 'expanded-source.json', stats)
    print('EXPANDED_SOURCE_PAIR_BANK', dataset, len(indices), groups, flush=True)
    return tuple(torch.cat((old.unflatten(0, (groups, old_per)), new.unflatten(0, (groups, old_per))), dim=1)
                 .flatten(0, 1) for old, new in zip(original, fresh, strict=True))
