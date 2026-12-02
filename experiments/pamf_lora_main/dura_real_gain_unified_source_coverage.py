"""Receiver-balanced source pairs and soft pairwise identity margins."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired


NAMESPACE = 'unified-source-coverage-v1'


def balanced_rows(allowed, used, cached, domains, per_domain, rng):
    """Retain qualified cache rows and fill each source session from eligible U only."""
    selected = []
    available = allowed[~np.isin(allowed,used)]
    for group in np.unique(domains[allowed]):
        retained = cached[domains[cached] == group]
        pool = available[domains[available] == group]
        added = rng.choice(pool, per_domain - len(retained), replace=False)
        selected.append(rng.permutation(np.concatenate((retained,added))))
    return np.stack(selected)


def balanced_schedule(groups, per_group, steps, batch, rng):
    total = steps * batch
    epoch = groups * per_group
    visits = []
    for _ in range((total+epoch-1)//epoch):
        domain_order = rng.permutation(groups)
        by_domain = [domain * per_group + rng.permutation(per_group) for domain in domain_order]
        visits.append(np.stack(by_domain,axis=1).reshape(-1))
    return np.concatenate(visits)[:total].reshape(steps,batch)


def source_domains(rt, source):
    # This runs after binding the immutable upstream module tree.
    from experiments.pamf_lora_main.dura_real_gain_fit import LORA_GAIN, WISIG_CACHE

    runs = Path(rt['project'])/'runs'
    if rt['dataset'] == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint

        fit = read(runs/LORA_GAIN/'frequency_inphase_native'/'fit-inputs.json')
        root = Path(fit['source_root'])
        iq, receivers, _, _ = joint.source_role(root,joint.source_contract(root),'U_s')
        if iq.shape != source.shape or Path(iq.filename) != Path(source.filename):
            raise ValueError('Unexpected LoRa source U identity')
        names, codes = np.unique(receivers,return_inverse=True)
        if len(names) != 5:
            raise ValueError('Expected five LoRa source receivers')
        return codes, names
    root = runs/WISIG_CACHE/'cache'/'train'
    rx, day = (np.load(root/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in ('rx','day'))
    if rx.shape != day.shape or rx.shape != (len(source),):
        raise ValueError('Unexpected WiSig source receiver/session order')
    domain_pairs = [(r,d) for r in (1,3,4,6,8) for d in (1,2,3)]
    assigned = np.full(len(source),-1,dtype=np.int64)
    for i,(r,d) in enumerate(domain_pairs):
        assigned[(rx==r)&(day==d)] = i
    return assigned, tuple(f'rx{r}:day{d}' for r,d in domain_pairs)


def render_lora_chunk(job):
    from experiments.pamf_lora_main.w24_native_full_channel import native_full_view

    visit, scene, receiver, rows, waves = job
    return np.stack([native_full_view(wave,scene,receiver,int(row),f'{NAMESPACE}/{visit}',fast=True)
                     for row,wave in zip(rows,waves,strict=True)])


def lora_pairs(rt, packets, indices, domains, names, routes, cache_positions, cached):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES

    size, width = packets.shape
    observed = np.empty((2,size,width),dtype=packets.dtype)
    from_cache = cache_positions >= 0
    if from_cache.any():
        select = torch.tensor(cache_positions[from_cache].tolist(),dtype=torch.long,device=cached.device)
        observed[0,from_cache] = np.from_dlpack(cached.index_select(0,select).cpu())
    release = Path(rt['release_root'])
    jobs = []
    for visit in (0,1):
        route = (routes + 3*visit) % len(SOURCE_SCENES)
        need = np.ones(size,dtype=bool) if visit else ~from_cache
        for domain, receiver in enumerate(names):
            for k,scene in enumerate(SOURCE_SCENES):
                chosen = np.flatnonzero((domains==domain)&(route==k)&need)
                jobs.extend((visit,scene,str(receiver),chosen[i:i+64]) for i in range(0,len(chosen),64))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),
                             initializer=_select_channel_code,initargs=(release/'code',)) as pool:
        work = ((visit,scene,receiver,indices[positions],packets[positions])
                for visit,scene,receiver,positions in jobs)
        for i,((visit,_,__,positions),output) in enumerate(zip(jobs,pool.map(render_lora_chunk,work),strict=True),1):
            observed[visit,positions] = output
            if i % 40 == 0 or i == len(jobs):
                print('NATIVE_SOURCE_RENDER_CHUNKS',i,len(jobs),flush=True)
    return observed


@torch.no_grad()
def prepare_source(rt, original, source, ids, model, teacher, *, batch, smoke, proof):
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES, source_routed_view

    cached_rows, used, cached_clean, cached_view, cached_logits, probe = paired.load_source_cache(
        rt,original,ids,model,teacher,batch)
    allowed = np.asarray(ids)
    domains, names = source_domains(rt,source)
    if not np.isin(domains[allowed],np.arange(len(names))).all():
        raise ValueError('A legal source U row has no registered receiver/session')
    rng = np.random.default_rng(proof['seed'])
    if smoke:
        # Keep real renderer, cache and new-row paths exercised without opening any query.
        fit_rows = balanced_rows(allowed, used, np.empty(0,dtype=allowed.dtype), domains, batch, rng)
        indices = np.concatenate((cached_rows[:1],fit_rows.ravel()[:batch-1]))
        schedule = np.arange(batch).reshape(1,batch)
    else:
        fit_rows = balanced_rows(allowed, used, cached_rows, domains, proof['source_per_session'], rng)
        indices = fit_rows.ravel()
        schedule = balanced_schedule(len(names),fit_rows.shape[1],proof['steps'],batch,rng)
    cache_lookup = np.full(len(source),-1,dtype=np.int64)
    cache_lookup[cached_rows] = np.arange(len(cached_rows))
    positions = cache_lookup[indices]
    from_cache = positions >= 0
    if not smoke and int(from_cache.sum()) != len(cached_rows):
        raise ValueError('Balanced source fit did not preserve its registered cache membership')
    original_group = domains[indices]
    routes = np.empty(len(indices),dtype=np.int64)
    for i in range(len(names)):
        group = np.flatnonzero(original_group==i)
        routes[group] = rng.permutation(np.arange(len(group)) % len(SOURCE_SCENES))
    source_io = original.joint.source_io
    packets = source_io.packet_arrays(source,indices,rt['dataset'])
    clean = source_io.unit_iq(packets)
    cached_target = torch.tensor(np.flatnonzero(from_cache).tolist(),dtype=torch.long,device=clean.device)
    fresh_target = torch.tensor(np.flatnonzero(~from_cache).tolist(),dtype=torch.long,device=clean.device)
    cached_source = torch.tensor(positions[from_cache].tolist(),dtype=torch.long,device=clean.device)
    clean.index_copy_(0,cached_target,cached_clean.index_select(0,cached_source))
    logits = torch.empty((len(clean),cached_logits.shape[1]),dtype=torch.float32,device=clean.device)
    logits.index_copy_(0,cached_target,cached_logits.index_select(0,cached_source))
    fresh_logits = torch.cat([teacher(x) for x in clean.index_select(0,fresh_target).split(probe)])
    logits.index_copy_(0,fresh_target,fresh_logits)

    sys.path.insert(0,str(Path(rt['release_root']).resolve()))
    if rt['dataset'] == 'lora':
        routes[from_cache] = positions[from_cache] % len(SOURCE_SCENES)
        left,right = lora_pairs(rt,packets,indices,original_group,names,routes,positions,cached_view)
    else:
        def render(visit):
            return source_routed_view(Path(rt['project']),source,indices,(routes+3*visit)%len(SOURCE_SCENES),
                                      namespace=f'{NAMESPACE}/{visit}',archive_code=Path(rt['frozen_sources']['G'])/'code',
                                      normalize_rms=True)
        left,right=render(0),render(1)
    left,right=(original.joint.as_complex(x) for x in (left,right))
    if not smoke:
        with (Path(rt['run_root'])/'legal-source-pairs.pt').open('xb') as stream:
            torch.save(dict(physical_u_rows=indices.tolist(),source_group_rows=original_group.tolist(),
                            source_groups=list(map(str,names)),namespace=NAMESPACE,
                            clean=clean.cpu(),left=left.cpu(),right=right.cpu(),clean_logits=logits.cpu()),stream)
    print('NATIVE_SOURCE_GROUP_COVERAGE',len(indices),len(names),int(from_cache.sum()),flush=True)
    return clean,left,right,logits,probe,schedule


def soft_order_margin(logits, reference):
    """Penalize a lost clean class ordering using only soft teacher scores."""
    fixed = reference.detach()
    probability = fixed.softmax(-1)
    weight = (probability[..., :, None]-probability[..., None, :]).clamp_min(0)
    margin = (fixed[..., :, None]-fixed[..., None, :]).clamp(0.,1.)
    actual = logits[..., :, None]-logits[..., None, :]
    penalty = (margin-actual).clamp_min(0.)
    return (penalty * weight).sum((-2,-1)) / weight.sum((-2,-1)).clamp_min(1e-6)
