"""R18. Support, then fixed queries, then an independent scoring process."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import read, write, require
from .episodic_experiment import split_rows
from .episodic_io import load_task
from .milkr.prior_fusion import head_columns
from .milkr.scalr_shared import Head, MODES, coordinates, protect, predict_one
from .r42_suite_worker import _decisions, _restore, orbit_features, subset
from .scalr_pilot import _freeze

CONFIG = 'configs/pamf_phase2_scalr_shared_20261226.json'
ARMS = (*MODES, 'stable', 'parallel', 'R42')


def correction(cfg):
    if cfg.get('solver')=='guard':
        from .milkr import scalr_guard
        return scalr_guard
    if cfg.get('solver')=='spectral':
        from .milkr import scalr_spectral
        return scalr_spectral
    if cfg.get('solver')=='modulate':
        from .milkr import scalr_modulate
        return scalr_modulate
    if cfg.get('solver')=='relative':
        from .milkr import scalr_relative
        return scalr_relative
    if cfg.get('solver')=='survival':
        from .milkr import scalr_survival
        return scalr_survival
    if cfg.get('solver')=='quantile':
        from .milkr import scalr_quantile
        return scalr_quantile
    if cfg.get('solver')=='prefix':
        from .milkr import scalr_prefix
        return scalr_prefix
    if cfg.get('solver')=='frontier':
        from .milkr import scalr_frontier
        return scalr_frontier
    if cfg.get('solver')=='wave':
        from .milkr import scalr_wave
        return scalr_wave
    if cfg.get('solver')=='quality':
        from .milkr import scalr_quality
        return scalr_quality
    if cfg.get('solver')=='pressure':
        from .milkr import scalr_pressure
        return scalr_pressure
    if cfg.get('solver')=='admission':
        from .milkr import scalr_admission
        return scalr_admission
    if cfg.get('solver')=='resample':
        from .milkr import scalr_resample
        return scalr_resample
    if cfg.get('solver')=='cohort':
        from .milkr import scalr_cohort
        return scalr_cohort
    return None


def parent_solver(cfg):
    return {'guard':'spectral','spectral':'modulate','modulate':'relative','relative':'survival','survival':'quantile','quantile':'prefix','prefix':'frontier','frontier':'wave','wave':'pressure','quality':'pressure','admission':'resample','pressure':'resample'}.get(cfg.get('solver'),'local')


def arms(cfg):
    if cfg.get('solver') in ('revisit','fresh_revisit'):
        from .scalr_confirm import REVISIT_ARMS
        return REVISIT_ARMS
    if cfg.get('solver') in ('neighbor','fresh_neighbor'):
        from .scalr_confirm import NEIGHBOR_ARMS
        return NEIGHBOR_ARMS
    if cfg.get('solver') in ('align','fresh_align'):
        from .scalr_confirm import ALIGN_ARMS
        return ALIGN_ARMS
    if cfg.get('solver') in ('contrast','fresh_contrast'):
        from .scalr_confirm import CONTRAST_ARMS
        return CONTRAST_ARMS
    if cfg.get('solver') in ('reconcile','fresh_reconcile'):
        from .scalr_confirm import RECONCILE_ARMS
        return RECONCILE_ARMS
    if cfg.get('solver') in ('accord','fresh_accord'):
        from .scalr_confirm import ACCORD_ARMS
        return ACCORD_ARMS
    if cfg.get('solver') in ('renew','fresh_renew'):
        from .scalr_confirm import RENEW_ARMS
        return RENEW_ARMS
    if cfg.get('solver') in ('prism','fresh_prism'):
        from .scalr_confirm import PRISM_ARMS
        return PRISM_ARMS
    if cfg.get('solver') in ('concord','fresh_concord'):
        from .scalr_confirm import CONCORD_ARMS
        return CONCORD_ARMS
    if cfg.get('solver') in ('exchange','fresh_exchange'):
        from .scalr_confirm import EXCHANGE_ARMS
        return EXCHANGE_ARMS
    if cfg.get('solver') in ('rephase','fresh_rephase'):
        from .scalr_confirm import REPHASE_ARMS
        return REPHASE_ARMS
    if cfg.get('solver') in ('quorum','fresh_quorum'):
        from .scalr_confirm import QUORUM_ARMS
        return QUORUM_ARMS
    if cfg.get('solver') in ('revision','replay_revision','confirm_revision','fresh_revision'):
        from .scalr_confirm import REVISION_ARMS
        return REVISION_ARMS
    if cfg.get('solver') in ('periodic','replay_periodic','confirm_periodic','fresh_periodic'):
        from .scalr_confirm import PERIODIC_ARMS
        return PERIODIC_ARMS
    if cfg.get('solver') in ('endorse','replay_endorse','confirm_endorse'):
        from .scalr_confirm import ENDORSE_ARMS
        return ENDORSE_ARMS
    if cfg.get('solver') in ('coherent','replay_coherent','confirm_coherent'):
        from .scalr_confirm import COHERENT_ARMS
        return COHERENT_ARMS
    if cfg.get('solver') in ('cycle','confirm_cycle'):
        from .scalr_confirm import CYCLE_ARMS
        return CYCLE_ARMS
    if cfg.get('solver') in ('witness','confirm_witness'):
        from .scalr_confirm import WITNESS_ARMS
        return WITNESS_ARMS
    if cfg.get('solver') in ('subband','confirm_subband'):
        from .scalr_confirm import SUBBAND_ARMS
        return SUBBAND_ARMS
    if cfg.get('solver')=='confirm_guard':
        from .scalr_confirm import GUARD_ARMS
        return GUARD_ARMS
    if cfg.get('solver')=='confirm_spectral':
        from .scalr_confirm import SPECTRAL_ARMS
        return SPECTRAL_ARMS
    if cfg.get('solver')=='confirm_modulate':
        from .scalr_confirm import MODULATE_ARMS
        return MODULATE_ARMS
    if cfg.get('solver')=='confirm_relative':
        from .scalr_confirm import RELATIVE_ARMS
        return RELATIVE_ARMS
    if cfg.get('solver')=='confirm_survival':
        from .scalr_confirm import SURVIVAL_ARMS
        return SURVIVAL_ARMS
    if cfg.get('solver')=='confirm_quantile':
        from .scalr_confirm import QUANTILE_ARMS
        return QUANTILE_ARMS
    if cfg.get('solver')=='confirm_prefix':
        from .scalr_confirm import PREFIX_ARMS
        return PREFIX_ARMS
    if cfg.get('solver')=='confirm_wave':
        from .scalr_confirm import WAVE_ARMS
        return WAVE_ARMS
    if cfg.get('solver')=='confirm_pressure':
        from .scalr_confirm import ARMS as confirm_arms
        return confirm_arms
    if correction(cfg):
        parent = parent_solver(cfg)
        return (*arms(dict(cfg,solver=parent)), *correction(cfg).NAMES)
    if cfg.get('solver')=='cold':
        from .milkr.scalr_cold import MODES as cold_modes
        return cold_modes
    if cfg.get('solver') == 'local':
        from .milkr.scalr_local import ARMS as candidates, HELD
        return (*ARMS, *candidates, *HELD)
    if 'previous_predictions' in cfg:
        from .milkr.scalr_transfer import VARIANTS
        return (*ARMS, *VARIANTS)
    return ARMS


def validate_observation(cfg):
    if cfg.get('solver') in ('revisit','fresh_revisit','neighbor','fresh_neighbor','align','fresh_align','contrast','fresh_contrast','reconcile','fresh_reconcile','accord','fresh_accord','renew','fresh_renew','prism','fresh_prism','concord','fresh_concord','exchange','fresh_exchange','rephase','fresh_rephase','quorum','fresh_quorum','revision','replay_revision','confirm_revision','fresh_revision','periodic','replay_periodic','confirm_periodic','fresh_periodic','endorse','replay_endorse','confirm_endorse','coherent','replay_coherent','confirm_coherent','cycle','confirm_cycle','witness','confirm_witness','subband','confirm_subband','budget','frontier','prefix','quantile','survival','relative','modulate','spectral','guard','confirm_prefix','confirm_quantile','confirm_survival','confirm_relative','confirm_modulate','confirm_spectral','confirm_guard'):
        require(cfg['paths']==['S0Q0'] and cfg.get('restoration') is False,
                'Raw support and queries required')


def context(config):
    cfg = read(config)
    validate_observation(cfg)
    project = Path.cwd().parents[1]
    rt = read(project/'releases'/(cfg['parent']+'-release')/'runtime.json')
    require(rt['code_commit'] == cfg['parent_commit'] and rt['arm'] == 'R42'
            and cfg['seed'] in rt['model_seeds'] and Path(rt['project']) == project,
            'Wrong source parent')
    root = project/'runs'/cfg['run_id']
    rt.update(run_id=cfg['run_id'], model_seeds=[cfg['seed']], release_root=str(Path.cwd()),
              run_root=str(root))
    return cfg, rt, root


def task_dir(root, path, u):
    return root/path/u['pool']/u['episode']/u['rx']


def bindings(cfg, rt, u):
    cap = Path(rt['data_root'])/'capsules'/u['pool']/u['episode']/u['rx']
    m = read(cap/'manifest.json')
    require(m['capsule_id'] == ':'.join((Path(rt['data_root']).name, u['pool'], u['episode'], u['rx']))
            and m['receiver'] == u['rx'] and m['protocol_schema'] == 'p2_min_v1'
            and m['phase2_data_status'] == 'VALIDATED_ONCE', 'Unexpected task')
    return cap, m['capsule_id']


def mapping(reader, bridge, engine, columns, iq, batch, *, include_wave=False):
    if engine is not None:
        iq = _restore(engine, iq, 'cuda:0', batch, True)
    features, _ = orbit_features(reader, iq, 'cuda:0', batch, True)
    mapped = bridge.transform(features, restored=engine is not None, old_columns=columns)
    if include_wave:
        mapped['observed_iq'] = iq
    return mapped


def matched(directory, capsule, spec, arm, path, stage, seed):
    done, payload = read(directory/'complete.json'), read(directory/'predictions.json')
    require(done['status'] == 'PREDICTIONS_COMPLETE' and done['truth_read'] is False
            and done['capsule_id'] == capsule == payload['capsule_id'] and payload['model_seed'] == seed,
            'Mismatched control')
    entry, = [v for v in payload['rows'] if v['arm'] == arm and v['stage'] == stage
              and v['input_path'] == path and v['split_id'] == spec['split_id']]
    require(entry['registered_classes'] == spec['registered_classes'], 'Control class order')
    file = (directory/entry['prediction']).resolve()
    require(file.is_file(), 'Missing control file')
    return str(file)


def historical(cfg, rt, u, path, capsule, spec):
    n = spec['new_count']
    runs = Path(rt['project'])/'runs'
    if 'previous_predictions' in cfg:
        prior = task_dir(runs/cfg['previous_predictions'], path, u)
        done = read(prior/'complete.json')
        require(done['capsule_id']==capsule and done['path']==path and done['seed']==cfg['seed']
                and done['truth_read'] is False and done['query_fit'] is False, 'Different parent row')
        entry, = [r for r in done['rows'] if r['split_id']==spec['split_id'] and r['n']==n]
        method = parent_solver(cfg)
        parent = arms(dict(cfg,solver=method)) if correction(cfg) else ARMS
        require(set(entry['files']) == set(parent).union([] if n else ['A0']), 'Incomplete parent')
        if cfg.get('solver')=='admission' and not n:
            entry['files']['odds'] = entry['files']['parallel']
        elif cfg.get('solver') in ('quantile','survival','relative','modulate','spectral','guard') and not n:
            entry['files'].update({a:entry['files']['prefix'] for a in correction(cfg).NAMES})
        elif correction(cfg) and not n and cfg['solver']!='prefix':
            entry['files'].update({a:entry['files']['parallel'] for a in correction(cfg).NAMES})
        if cfg.get('solver') == 'local' and not n:
            from .milkr.scalr_local import ARMS as candidates
            entry['files'].update({a:entry['files']['parallel'] for a in candidates})
        return entry['files']
    ref = runs/u['r42']/'predictions'/u['rx']
    stage = 'C' if n else 'B'
    def locate(directory, arm, route, phase):
        return matched(directory, capsule, spec, arm, route, phase, cfg['seed'])
    files = {'R42': locate(ref, 'R42', path, stage)}
    if not n:
        files['A0'] = locate(ref, 'LocalRidge', path[2:], 'A0')
    if path == 'S0Q0':
        r13 = runs/cfg['raw_parallel']/u['pool']/u['rx']/'predictions'
        files['parallel'] = locate(r13, 'parallel' if n else 'B_R', path, stage)
    return files


def predict(config, index, path):
    import torch
    from .milkr import scalr_persistence
    cfg, rt, root = context(config)
    u = cfg['units'][index]
    require(path in cfg['paths'], 'Unexpected input path')
    out = task_dir(root, path, u)
    out.mkdir(parents=True, exist_ok=False)
    reader, bridge, fixed = _freeze(cfg, rt)
    engine = None
    if path=='S1Q1':
        from .features import load_G
        engine = load_G(rt, 'cuda:0')
        probe = np.random.default_rng(0).normal(size=(2, 2, 256)).astype(np.float32)
        test = mapping(reader, bridge, engine, list(range(6)), probe, 2)
        require(np.isfinite(coordinates(test)).all(), 'DURA smoke')
        print('DURA_SMOKE_PASS', flush=True)
    cap, capsule = bindings(cfg, rt, u)
    models = [reader] + ([engine.pipeline.model] if engine is not None else [])
    before = [[v.clone() for v in model.state_dict().values()] for model in models]
    heads, parallels, specs, rows, fits = [], [], [], [], []
    transfer = cfg.get("previous_predictions")
    local = cfg.get('solver') == 'local'
    cohort = correction(cfg)
    if cohort:
        from .milkr import scalr_local as t20
        anchor_id = cfg.get('anchor_support',transfer)
        parent_dir = task_dir(Path(rt['project'])/'runs'/anchor_id, path, u)
        policies, committees = [], []
    elif local:
        from .milkr import scalr_local as t20
    elif transfer:
        from .milkr import scalr_transfer as t19
    cut = 0
    for n, sid in zip(cfg['sessions'], u['splits'], strict=True):
        task = load_task(cap, sid, stage='C' if n else 'B')
        spec = task['split']
        classes = spec['registered_classes']
        require(spec['k'] == cfg['shots'] and spec['new_count'] == n and spec['receiver'] == u['rx']
                and (not n or spec['support_indices'][:cut] == specs[-1]['support_indices']),
                'Mismatched registration')
        if not n:
            columns = head_columns(read(rt['source_contract'])['classes'], classes)
        specs.append(spec)
        tic = perf_counter()
        if not cohort:
            f = mapping(reader, bridge, engine, columns, task['support_x'][cut:], cfg['shots'])
            x, p = coordinates(f), f['teacher_probs']
        y, ids = task['support_y'][cut:], task['support_ids'][cut:]
        feature_s = perf_counter()-tic
        states = {}
        if cohort:
            source = parent_dir/f'local-{n}.npz'
            tic = perf_counter()
            states = t20.Step.load(source,heads)
            require(states.version == anchor_id+'/'+path+'/'+sid and tuple(classes)==states.names
                    and states.ids==tuple(map(str,task['support_ids']))
                    and np.array_equal(states.y,task['support_y']) and states.fixed==fixed,
                    'Mismatched historical support, source or path')
            reload_s = perf_counter()-tic
            tic = perf_counter()
            if cfg['solver'] in ('frontier','prefix','quantile','survival','relative','modulate','spectral','guard'):
                root_dir = Path(rt['project'])/'runs'
                wave_file = task_dir(root_dir/cfg.get('wave_support',transfer),path,u)/f'wave-{n}.npz'
                wave_bank = cohort.wave.Wave.load(wave_file,states)
                delta = wave_file.stat().st_size
                vote,rule,policy = None,None,None
                if n:
                    vote_file = task_dir(root_dir/cfg['committee_support'],path,u)/f'resample-{n}.npz'
                    correction_file = task_dir(root_dir/cfg['pressure_support'],path,u)/f'pressure-{n}.npz'
                    vote = cohort.votes.Committee.load(vote_file,states)
                    rule = cohort.wave.pressure.Pressure.load(correction_file,states.version)
                    delta += vote_file.stat().st_size+correction_file.stat().st_size
                reload_s += perf_counter()-tic
                fit_s,diag = 0.,{}
                if n and cfg['solver']=='frontier':
                    tic = perf_counter()
                    policy = cohort.Frontier.fit(heads+[states],wave_bank)
                    fit_s = perf_counter()-tic
                    file = out/f'frontier-{n}.npz'
                    policy.save(file)
                    policy = cohort.Frontier.load(file,states)
                    delta += file.stat().st_size
                    diag = dict(alpha=policy.alpha,beta=policy.beta,deficit=policy.deficit,
                                retained=policy.counts.tolist(),requested=policy.targets.tolist())
                if n and cfg['solver'] in ('quantile','survival'):
                    tic = perf_counter()
                    policy = cohort.Budget.fit(heads+[states],wave_bank)
                    fit_s = perf_counter()-tic
                    file = out/f"{cfg['solver']}-{n}.npz"
                    policy.save(file)
                    policy = cohort.Budget.load(file,states)
                    delta += file.stat().st_size
                    diag = dict(shifts=policy.bias.tolist(),support_counts_and_bounds=policy.stats.tolist())
                if n and cfg['solver']=='spectral':
                    tic = perf_counter()
                    policy = cohort.Spectral.fit(states,wave_bank)
                    fit_s = perf_counter()-tic
                    file = out/f'spectral-{n}.npz'
                    policy.save(file)
                    policy = cohort.Spectral.load(file,states)
                    delta += file.stat().st_size
                    diag = dict(spectral_bytes=file.stat().st_size)
                if n and cfg['solver']=='guard':
                    tic = perf_counter()
                    file = task_dir(root_dir/transfer,path,u)/f'spectral-{n}.npz'
                    policy = cohort.Spectral.load(file,states)
                    reload_s += perf_counter()-tic
                    delta += file.stat().st_size
                entry = (wave_bank,vote,rule)
                policies.append(entry if cfg['solver'] in ('prefix','relative','modulate') else (entry,policy))
            elif cfg['solver']=='wave':
                wave_iq = task['support_x'][cut:]
                if engine is not None:
                    wave_iq = _restore(engine,wave_iq,'cuda:0',cfg['shots'],True)
                feature_s = perf_counter()-tic
                committee,correction_state = None,None
                delta = 0
                tic = perf_counter()
                if n:
                    source_dir = Path(rt['project'])/'runs'
                    vote_file = task_dir(source_dir/cfg['committee_support'],path,u)/f'resample-{n}.npz'
                    rule_file = task_dir(source_dir/transfer,path,u)/f'pressure-{n}.npz'
                    committee = cohort.pressure.votes.Committee.load(vote_file,states)
                    correction_state = cohort.pressure.Pressure.load(rule_file,states.version)
                    delta = vote_file.stat().st_size+rule_file.stat().st_size
                reload_s += perf_counter()-tic
                tic = perf_counter()
                wave = cohort.Wave.append(states,wave_iq,policies[-1][0] if n else None)
                fit_s = perf_counter()-tic
                file = out/f'wave-{n}.npz'
                wave.save(file)
                policies.append((cohort.Wave.load(file,states),committee,correction_state))
                delta += file.stat().st_size
                diag = dict(feature_s_shared=feature_s,wave_bytes=file.stat().st_size)
            elif cfg['solver']=='quality' and n:
                pressure_file = task_dir(Path(rt['project'])/'runs'/transfer,path,u)/f'pressure-{n}.npz'
                base_pressure = cohort.pressure.Pressure.load(pressure_file,states.version)
                reload_s += perf_counter()-tic
                tic = perf_counter()
                weights = cohort.Weights.fit(states)
                fit_s = perf_counter()-tic
                file = out/f'quality-{n}.npz'
                weights.save(file)
                policies.append((cohort.Weights.load(file,states),base_pressure))
                delta = file.stat().st_size + pressure_file.stat().st_size
                diag = dict(fold_correlations=weights.corr.tolist())
            elif cfg['solver']=='pressure' and n:
                source_committee = task_dir(Path(rt['project'])/'runs'/transfer,path,u)/f'resample-{n}.npz'
                committee = cohort.votes.Committee.load(source_committee,states)
                reload_s += perf_counter()-tic
                if not committees:
                    committees.append(None)
                committees.append(committee)
                tic = perf_counter()
                rule = cohort.Pressure.fit(heads+[states])
                fit_s = perf_counter()-tic
                file = out/f'pressure-{n}.npz'
                rule.save(file)
                policies.append(cohort.Pressure.load(file,states.version))
                delta = file.stat().st_size+source_committee.stat().st_size
                diag = dict(old_missed=rule.old_missed,new_missed=rule.new_missed,valid=rule.valid,
                            hard=rule.hard,soft=rule.soft,extra_pressure_bytes=file.stat().st_size)
            elif cfg['solver']=='admission':
                if n:
                    file = task_dir(Path(rt['project'])/'runs'/transfer,path,u)/f'resample-{n}.npz'
                    fit_s = 0.
                else:
                    file = out/'admission-0.npz'
                    policy = cohort.Committee.fit(states)
                    fit_s = perf_counter()-tic
                    policy.save(file)
                tic = perf_counter()
                policies.append(cohort.Committee.load(file,states))
                reload_s += perf_counter()-tic
                delta = file.stat().st_size
                diag = dict(folds=len(policies[-1].models),committee_reused=bool(n))
            elif n:
                file = out/f"{cfg['primary']}-{n}.npz"
                if cfg['solver']=='resample':
                    policy = cohort.Committee.fit(states)
                    fit_s = perf_counter()-tic
                    policy.save(file)
                    policies.append(cohort.Committee.load(file,states))
                    diag = dict(folds=len(policy.models))
                else:
                    policy = cohort.Policy.fit(heads+[states])
                    fit_s = perf_counter()-tic
                    cohort.save(file,policy,states.version)
                    policies.append(cohort.load(file,states.version))
                    diag = dict(valid=policy.valid, displaced=policy.displaced, blocked=policy.blocked,
                                eligible=policy.eligible, cap=policy.cap)
                delta = file.stat().st_size
            else:
                policies.append(None)
                delta, fit_s, diag = 0, 0., {}
            fits.append(dict(n=n,mode=cfg['primary'],reload_s=reload_s,fit_s=fit_s,new_rows=len(y),
                             feature_source='R20 same support state',bytes=source.stat().st_size+delta,
                             policy_bytes=delta,**diag))
        elif local:
            tic = perf_counter()
            current = t20.Step.register(classes, f, y, ids, path, cfg['run_id']+'/'+path+'/'+sid,
                                        fixed, heads)
            fit_s = perf_counter()-tic
            filename = out/f'local-{n}.npz'
            current.save(filename)
            tic = perf_counter()
            states = t20.Step.load(filename, heads)
            fits.append(dict(n=n, mode='local_full', fit_s=fit_s, reload_s=perf_counter()-tic,
                             new_rows=len(y), feature_s_shared=feature_s, bytes=filename.stat().st_size,
                             coefficients=states.coef.tolist(), scales=states.scales.tolist()))
        elif transfer:
            tic = perf_counter()
            current = t19.Transfer.register(classes, x, p, y, ids, path, cfg['run_id']+'/'+path+'/'+sid,
                                            heads[-1] if n else None)
            fit_s = perf_counter()-tic
            filename = out/f'transfer-{n}.npz'
            current.save(filename)
            states = t19.Transfer.load(filename)
            fits.append(dict(n=n, mode='continual', fit_s=fit_s, new_rows=len(y), feature_s_shared=feature_s,
                             bytes=filename.stat().st_size, coefficients=states.coefficients['continual'].tolist()))
        else:
            for mode in MODES:
                tic = perf_counter()
                head = Head.register(mode, classes, x, p, y, ids, path, cfg['run_id']+'/'+path+'/'+sid,
                                     heads[-1][mode] if n else None)
                fit_s = perf_counter()-tic
                filename = out/f'{mode}-{n}.npz'
                head.save(filename)
                states[mode] = Head.load(filename)
                err, seconds = head.verify_block() if n and (mode.startswith('old') or mode=='identity') else (None, None)
                fits.append(dict(n=n, mode=mode, df=head.df, shrinkage=head.rho.tolist(),
                                 fit_s=fit_s, new_rows=len(y), feature_s_shared=feature_s,
                                 bytes=filename.stat().st_size, batch_factor_s=seconds, block_error=err))
        heads.append(states)
        if engine is not None and not transfer:
            tic = perf_counter()
            parallels.append(scalr_persistence.fit(f, f['z_id'], p, y, ids, fixed,
                              parallels[-1] if n else None, parallels[0] if n else None))
            fits.append(dict(n=n, mode='parallel', fit_s=perf_counter()-tic))
        cut += len(y)
        rows.append(dict(n=n, split_id=sid, files=historical(cfg, rt, u, path, capsule, spec)))
        print('FITTED', index, path, n, cut, flush=True)
    write(out/'fits.json', fits)
    # The final complement is the union of all stages. Only the matching subset is scored.
    union = split_rows(cap, specs[-1])
    bank = np.load(cap/'received.npy', mmap_mode='r')
    pos = np.full(len(bank), -1, np.int64)
    pos[union] = np.arange(len(union))
    tic = perf_counter()
    f = mapping(reader, bridge, engine, columns, bank[union], rt['batch_size'],
                include_wave=cfg.get('solver') in ('wave','frontier','prefix','quantile','survival','relative','modulate','spectral','guard'))
    print('FEATURES', path, len(union), flush=True)
    feature_seconds = perf_counter()-tic
    tic = perf_counter()
    for t, (spec, row) in enumerate(zip(specs, rows, strict=True)):
        q = split_rows(cap, spec)
        require((pos[q] >= 0).all() and len(q)==spec['query_count'], 'Unexpected complement')
        names = spec['registered_classes']
        pending = set(arms(cfg))-set(row['files'])
        if cohort and not t and cfg['solver'] not in ('admission','prefix'):
            require(not pending, 'B must reuse the same prediction')
            continue
        buffers = {a: [] for a in pending}
        for start in range(0, len(q), rt['decision_batch']):
            take = pos[q[start:start+rt['decision_batch']]]
            batch = subset(f, take)
            bx, bp = coordinates(batch), batch['teacher_probs']
            if cohort:
                args = (heads[:t+1],policies[:t+1])
                if cfg['solver']=='pressure':
                    args = (heads[:t+1],committees[:t+1],policies[:t+1])
                scores = cohort.infer(*args,batch)[0]
                if start == 0:
                    result = cohort.predict_one(*args,subset(batch,np.array([0])))
                    require(np.allclose(result['scores'],scores[cfg['primary']][0],atol=1e-8,rtol=0),
                            'Correction single/batch drift')
                if not t and cfg['solver']=='admission':
                    scores.pop('odds')
            elif local:
                scores, _, _ = t20.infer(heads[:t+1], batch)
                if start == 0:
                    result = t20.predict_one(heads[:t+1], subset(batch, np.array([0])))
                    require(np.allclose(result['scores'], scores['local_full'][0], atol=1e-8, rtol=0),
                            'R20 single/batch drift')
                if t == 0:
                    scores = {a:scores[a] for a in t20.HELD}
            elif transfer:
                scores, _, _ = t19.infer(heads[:t+1], bx, bp)
                if start == 0:
                    result = t19.predict_one(heads[:t+1], subset(batch, np.array([0])))
                    require(np.allclose(result['scores'], scores['continual'][0], atol=1e-8, rtol=0),
                            'Transfer single/batch drift')
            else:
                scores = {a:h.predict(bx, bp)[0] for a,h in heads[t].items()}
                stable = None
                for j in range(t+1):
                    now = scores['joint'] if j == t else heads[j]['joint'].predict(bx, bp)[0]
                    stable = now if stable is None else protect(now, stable)
                scores['stable'] = stable
                if start == 0:
                    one = subset(batch, np.array([0]))
                    result = predict_one([a['joint'] for a in heads[:t+1]], one)
                    require(np.allclose(result['scores'], stable[0], atol=1e-8, rtol=0), 'Single/batch drift')
                if 'parallel' in pending:
                    scores['parallel'] = parallels[t].evaluate(batch, batch['z_id'], bp)['parallel' if t else 'B_R']
            require(set(scores) == pending, 'Unregistered model')
            for a, values in scores.items():
                win, old = _decisions(values, names)
                order = np.argsort(-values, axis=1, kind='stable')[:, :5]
                buffers[a].append(np.column_stack((win, old, order)).astype(np.int16))
        for a, blocks in buffers.items():
            result = np.concatenate(blocks)
            file = out/f"pred-{a}-{row['n']}.npz"
            with file.open('xb') as stream:
                np.savez_compressed(stream, query_indices=q, predicted_indices=result[:,0],
                                    old_restricted_indices=result[:,1], top5=result[:,2:])
            row['files'][a] = str(file)
        print('PREDICTED', path, index, row['n'], len(q), flush=True)
    for model, frozen in zip(models, before):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(), frozen, strict=True)),
                'Frozen checkpoint mutated')
    write(out/'complete.json', dict(rows=rows, capsule_id=capsule, seed=cfg['seed'], path=path,
          feature_s=feature_seconds, decision_s=perf_counter()-tic,
          peak_bytes=torch.cuda.max_memory_reserved(), truth_read=False, query_fit=False,
          gpu=os.environ['CUDA_VISIBLE_DEVICES']))


def verify(cfg, rt, root):
    if cfg.get('solver')=='budget':
        from .scalr_budget_run import verify as verify_budget
        return verify_budget(cfg,rt,root)
    for path in cfg['paths']:
        for u in cfg['units']:
            cap, capsule = bindings(cfg, rt, u)
            done = read(task_dir(root, path, u)/'complete.json')
            require(done['capsule_id']==capsule and done['seed']==cfg['seed'] and done['path']==path
                    and done['truth_read'] is False and done['query_fit'] is False, 'Invalid worker')
            for row, sid, n in zip(done['rows'], u['splits'], cfg['sessions'], strict=True):
                require(row['split_id']==sid and row['n']==n and
                        set(row['files'])==set(arms(cfg)).union([] if n else ['A0']), 'Missing prediction')
                spec = read(cap/'splits'/(sid+'.json'))
                q = split_rows(cap, spec)
                for file in row['files'].values():
                    with np.load(file, allow_pickle=False) as pred:
                        require(np.array_equal(q, pred['query_indices']) and len(q)==spec['query_count']
                                and pred['predicted_indices'].shape == q.shape
                                and (not n or pred['old_restricted_indices'].shape == q.shape), 'Query mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch', 'predict', 'score'])
    parser.add_argument('--config', default=CONFIG)
    parser.add_argument('--index', type=int)
    parser.add_argument('--path', choices=['S0Q0', 'S1Q1'])
    args = parser.parse_args()
    if args.action == 'launch':
        from .scalr_shared_dispatch import launch
        launch(args.config)
    elif args.action == 'predict':
        if read(args.config).get('solver')=='budget':
            from .scalr_budget_run import predict as budget_predict
            budget_predict(args.config,args.index,args.path)
        elif read(args.config).get('solver') in ('revisit','fresh_revisit','neighbor','fresh_neighbor','align','fresh_align','contrast','fresh_contrast','reconcile','fresh_reconcile','accord','fresh_accord','renew','fresh_renew','prism','fresh_prism','concord','fresh_concord','exchange','fresh_exchange','rephase','fresh_rephase','quorum','fresh_quorum','revision','replay_revision','confirm_revision','fresh_revision','periodic','replay_periodic','confirm_periodic','fresh_periodic','endorse','replay_endorse','confirm_endorse','coherent','replay_coherent','confirm_coherent','cycle','confirm_cycle','witness','confirm_witness','subband','confirm_subband','confirm_pressure','confirm_wave','confirm_prefix','confirm_quantile','confirm_survival','confirm_relative','confirm_modulate','confirm_spectral','confirm_guard'):
            from .scalr_confirm import predict as confirm_predict
            confirm_predict(args.config,args.index,args.path)
        elif read(args.config).get('solver')=='cold':
            from .scalr_cold_run import predict as cold_predict
            cold_predict(args.config,args.index,args.path)
        else:
            predict(args.config, args.index, args.path)
    else:
        if read(args.config).get('solver')=='budget':
            from .scalr_budget_score import score
        else:
            from .scalr_shared_score import score
        score(args.config)
