"""Fresh-receiver confirmation. No target state or decision is imported from development."""
from time import perf_counter

import numpy as np

from .episodic_experiment import split_rows
from .episodic_io import load_task
from .io import read, write, require
from .milkr import scalr_local as loc, scalr_pressure as method, scalr_wave as wave, scalr_prefix as prefix, scalr_quantile as budget, scalr_relative as relative, scalr_modulate as modulate
from .milkr import scalr_spectral as spectral, scalr_guard as guard, scalr_subband as subband, scalr_witness as witness, scalr_cycle as cycle, scalr_coherent as coherent, scalr_endorse as endorse, scalr_periodic as periodic, scalr_revision as revision, scalr_quorum as quorum, scalr_rephase as rephase, scalr_exchange as exchange, scalr_concord as concord, scalr_prism as prism, scalr_renew as renew
from .milkr.prior_fusion import head_columns
from .r42_suite_worker import _decisions, subset
from .scalr_pilot import _freeze
from .scalr_registration import Registration
from .scalr_shared_run import bindings, context, mapping, task_dir, matched

ARMS = ('R42','parallel','pressure',*loc.HELD)
WAVE_ARMS = ('R42','parallel','pressure','wave_old','wave',*wave.HELD)


PREFIX_ARMS = (*WAVE_ARMS,'prefix')
QUANTILE_ARMS = (*PREFIX_ARMS,'quantile')
RELATIVE_ARMS = ('R42','parallel','wave','prefix','relative',*wave.HELD)
REPHASE_ARMS = ('R42','parallel','cycle','coherent','endorse','periodic','revision',*rephase.NAMES,*rephase.HELD)
EXCHANGE_ARMS = (*REPHASE_ARMS,*exchange.NAMES,*exchange.DIAGNOSTICS)
CONCORD_ARMS = (*EXCHANGE_ARMS,*concord.NAMES,'concord_start')
PRISM_ARMS = (*CONCORD_ARMS,*prism.NAMES,'prism_start')
RENEW_ARMS = (*CONCORD_ARMS,*renew.NAMES,'renew_start')
ACCORD_ARMS = (*CONCORD_ARMS,*renew.ACCORD,'accord_start')
RECONCILE_ARMS = (*ACCORD_ARMS,*renew.RECONCILE,'reconcile_start')
CONTRAST_ARMS = (*RECONCILE_ARMS,*renew.CONTRAST,'contrast_start')
ALIGN_ARMS = (*RECONCILE_ARMS,*renew.ALIGN,'align_start')
NEIGHBOR_ARMS = (*ALIGN_ARMS,*renew.near.NAMES,'neighbor_start',*renew.near.HELD)
REVISIT_ARMS = (*NEIGHBOR_ARMS,*renew.revisit.NAMES,'revisit_start',*renew.revisit.HELD)
QUORUM_ARMS = ('R42','parallel','cycle','coherent','endorse','periodic','revision',*quorum.NAMES,*periodic.HELD)
REVISION_ARMS = ('R42','parallel','cycle','coherent','endorse','periodic',*revision.NAMES,*periodic.HELD)
PERIODIC_ARMS = ('R42','parallel','cycle','coherent','endorse',*periodic.NAMES,*periodic.HELD)
ENDORSE_ARMS = ('R42','parallel','spectral','band_free','subband','cycle','coherent',*endorse.NAMES,*coherent.HELD)
COHERENT_ARMS = ('R42','parallel','spectral','band_free','subband','cycle',*coherent.NAMES,*coherent.HELD)
CYCLE_ARMS = ('R42','parallel','spectral','band_free','subband',*cycle.NAMES,*cycle.HELD)
WITNESS_ARMS = ('R42','parallel','spectral','band_free','subband',*witness.NAMES,*witness.HELD)
SUBBAND_ARMS = ('R42','parallel','spectral',*subband.NAMES,*subband.HELD)
GUARD_ARMS = ('R42','parallel','prefix','spectral',*guard.NAMES,*spectral.HELD)
SPECTRAL_ARMS = ('R42','parallel','wave','prefix','modulate',*spectral.NAMES)
MODULATE_ARMS = (*RELATIVE_ARMS,'modulate')
SURVIVAL_ARMS = ('R42','parallel','wave','prefix','quantile','survival',*wave.HELD)


def check_plan(cfg):
    if cfg['solver'] in ('coherent','replay_coherent','confirm_coherent','endorse','replay_endorse','confirm_endorse',
                          'periodic','replay_periodic','confirm_periodic','fresh_periodic',
                          'revisit','fresh_revisit','neighbor','fresh_neighbor','align','fresh_align','contrast','fresh_contrast','reconcile','fresh_reconcile','accord','fresh_accord','renew','fresh_renew','prism','fresh_prism','concord','fresh_concord','exchange','fresh_exchange','rephase','fresh_rephase','quorum','fresh_quorum','revision','replay_revision','confirm_revision','fresh_revision'):
        receivers = ('2-1','20-1','7-14','7-7','8-8')
        seed,episode,pools,rxs,source = {
            'revisit':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                         '20261227-phase2-scalr-neighbor-mix03-s2026092701-r88'),
            'fresh_revisit':(2026092702,'MIX02',('P02','P03'),receivers,
                               '20261227-phase2-scalr-neighbor-mix02-s2026092702-r89'),
            'neighbor':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                          '20261227-phase2-scalr-align-mix03-s2026092701-r86'),
            'fresh_neighbor':(2026092702,'MIX02',('P02','P03'),receivers,
                                '20261227-phase2-scalr-align-mix02-s2026092702-r87'),
            'align':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                     '20261227-phase2-scalr-reconcile-mix03-s2026092701-r82'),
            'fresh_align':(2026092702,'MIX02',('P02','P03'),receivers,
                           '20261227-phase2-scalr-reconcile-mix02-s2026092702-r83'),
            'contrast':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                        '20261227-phase2-scalr-reconcile-mix03-s2026092701-r82'),
            'fresh_contrast':(2026092702,'MIX02',('P02','P03'),receivers,
                              '20261227-phase2-scalr-reconcile-mix02-s2026092702-r83'),
            'reconcile':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                         '20261227-phase2-scalr-accord-mix03-s2026092701-r80'),
            'fresh_reconcile':(2026092702,'MIX02',('P02','P03'),receivers,
                               '20261227-phase2-scalr-accord-mix02-s2026092702-r81'),
            'accord':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                       '20261227-phase2-scalr-concord-mix03-s2026092701-r74'),
            'fresh_accord':(2026092702,'MIX02',('P02','P03'),receivers,
                             '20261227-phase2-scalr-concord-mix02-s2026092702-r75'),
            'renew':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                       '20261227-phase2-scalr-concord-mix03-s2026092701-r74'),
            'fresh_renew':(2026092702,'MIX02',('P02','P03'),receivers,
                             '20261227-phase2-scalr-concord-mix02-s2026092702-r75'),
            'prism':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                       '20261227-phase2-scalr-concord-mix03-s2026092701-r74'),
            'fresh_prism':(2026092702,'MIX02',('P02','P03'),receivers,
                             '20261227-phase2-scalr-concord-mix02-s2026092702-r75'),
            'concord':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                       '20261227-phase2-scalr-exchange-mix03-s2026092701-r72'),
            'fresh_concord':(2026092702,'MIX02',('P02','P03'),receivers,
                             '20261227-phase2-scalr-exchange-mix02-s2026092702-r73'),
            'exchange':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                        '20261227-phase2-scalr-rephase-mix03-s2026092701-r70'),
            'fresh_exchange':(2026092702,'MIX02',('P02','P03'),receivers,
                              '20261227-phase2-scalr-rephase-mix02-s2026092702-r71'),
            'rephase':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                       '20261226-phase2-scalr-revision-mix03-s2026092701-r64'),
            'fresh_rephase':(2026092702,'MIX02',('P02','P03'),receivers,
                             '20261226-phase2-scalr-revision-mix02-s2026092702-r67'),
            'quorum':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                      '20261226-phase2-scalr-revision-mix03-s2026092701-r64'),
            'fresh_quorum':(2026092702,'MIX02',('P02','P03'),receivers,
                            '20261226-phase2-scalr-revision-mix02-s2026092702-r67'),
            'revision':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                        '20261226-phase2-scalr-periodic-mix03-s2026092701-r60'),
            'replay_revision':(2026092703,'MIX08',('P02','P03'),receivers,
                               '20261226-phase2-scalr-periodic-mix08-s2026092703-r61'),
            'confirm_revision':(2026092704,'MIX01',('P02','P03'),receivers,
                                '20261226-phase2-scalr-periodic-mix01-s2026092704-r62'),
            'fresh_revision':(2026092702,'MIX02',('P02','P03'),receivers,
                              '20261226-phase2-scalr-periodic-mix02-s2026092702-r63'),
            'periodic':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                        '20261226-phase2-scalr-endorse-mix03-s2026092701-r57'),
            'replay_periodic':(2026092703,'MIX08',('P02','P03'),receivers,
                               '20261226-phase2-scalr-endorse-mix08-s2026092703-r58'),
            'confirm_periodic':(2026092704,'MIX01',('P02','P03'),receivers,
                                '20261226-phase2-scalr-endorse-mix01-s2026092704-r59'),
            'fresh_periodic':(2026092702,'MIX02',('P02','P03'),receivers,None),
            'coherent':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                        '20261226-phase2-scalr-cycle-mix03-s2026092701-r52'),
            'replay_coherent':(2026092703,'MIX08',('P02','P03'),receivers,
                               '20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53'),
            'confirm_coherent':(2026092704,'MIX01',('P02','P03'),receivers,None),
            'endorse':(2026092701,'MIX03',('P01',),('1-1','14-7'),
                       '20261226-phase2-scalr-coherent-mix03-s2026092701-r54'),
            'replay_endorse':(2026092703,'MIX08',('P02','P03'),receivers,
                              '20261226-phase2-scalr-coherent-mix08-s2026092703-r55'),
            'confirm_endorse':(2026092704,'MIX01',('P02','P03'),receivers,
                               '20261226-phase2-scalr-confirm-coherent-mix01-s2026092704-r56')
        }[cfg['solver']]
        require(cfg['primary']==cfg['solver'].split('_')[-1] and cfg['paths']==['S0Q0'] and cfg.get('restoration') is False
                and cfg['shots']==5 and cfg['sessions']==[0,5,10,20] and cfg['seed']==seed
                and cfg.get('reference_run')==source and not {'previous_predictions','committee_support',
                'wave_support','anchor_support','pressure_support'}.intersection(cfg),'Unexpected multi-delay inputs')
        require(len(cfg['units'])==len(pools)*len(rxs) and {(u['pool'],u['episode'],u['rx']) for u in cfg['units']}==
                {(pool,episode,rx) for pool in pools for rx in rxs},'Unexpected multi-delay matrix')
        return
    if cfg['solver'] in ('subband','witness','cycle'):
        source = ('20261226-phase2-scalr-subband-mix03-s2026092701-r48' if cfg['solver'] in ('witness','cycle')
                  else '20261226-phase2-scalr-spectral-mix03-s2026092701-r43')
        require(cfg['primary']==cfg['solver'] and cfg['paths']==['S0Q0'] and cfg.get('restoration') is False
                and cfg['shots']==5 and cfg['sessions']==[0,5,10,20] and cfg['seed']==2026092701
                and cfg['reference_run']==source
                and len(cfg['units'])==2 and {(u['pool'],u['episode'],u['rx']) for u in cfg['units']}==
                {('P01','MIX03','1-1'),('P01','MIX03','14-7')},'Unexpected raw development condition')
        return
    plans = {'confirm_cycle':(2026092703,'MIX08',('2-1','20-1','7-14','7-7','8-8')),
             'confirm_witness':(2026092704,'MIX07',('2-1','20-1','7-14','7-7','8-8')),
             'confirm_subband':(2026092703,'MIX06',('2-1','20-1','7-14','7-7','8-8')),
             'confirm_guard':(2026092702,'MIX05',('2-1','20-1','7-14','7-7','8-8')),
             'confirm_spectral':(2026092704,'MIX04',('2-1','20-1','7-14','7-7','8-8')),
             'confirm_modulate':(2026092703,'MIX02',('2-1','20-1','7-14','7-7','8-8')),
             'confirm_relative':(2026092702,'MIX01',('2-1','20-1','7-14','7-7','8-8')),
             'confirm_survival':(2026092702,'MIX08',('7-7','8-8')),
             'confirm_quantile':(2026092703,'MIX07',('20-1','7-14')),
             'confirm_prefix':(2026092704,'MIX06',('2-1',))}
    if cfg['solver'] in plans:
        seed,episode,receivers = plans[cfg['solver']]
        require(cfg['solver']=='confirm_'+cfg['primary'] and cfg['paths']==['S0Q0'] and cfg.get('restoration') is False
                and cfg['shots']==5 and cfg['sessions']==[0,5,10,20] and cfg['seed']==seed
                and not {'previous_predictions','committee_support','wave_support','reference_run',
                         'anchor_support','pressure_support'}.intersection(cfg),'Invalid raw confirmation')
        require(len(cfg['units'])==2*len(receivers) and {(u['pool'],u['episode'],u['rx']) for u in cfg['units']}==
                {(pool,episode,rx) for pool in ('P02','P03') for rx in receivers},'Unmatched receiver or episode')
        return
    physical = cfg['solver']=='confirm_wave'
    seed,episode,rxs = ((2026092703,'MIX05',('7-7','8-8')) if physical
                        else (2026092702,'MIX04',('20-1','7-14')))
    require(cfg['solver']=='confirm_'+cfg['primary'] and cfg['primary']==('wave' if physical else 'pressure')
            and cfg['paths']==['S1Q1'] and cfg['shots']==5 and cfg['sessions']==[0,5,10,20]
            and cfg['seed']==seed and not {'previous_predictions','committee_support'}.intersection(cfg)
            and 'anchor_support' not in cfg,'Wrong confirmation plan')
    require(len(cfg['units'])==4 and {(u['pool'],u['episode'],u['rx']) for u in cfg['units']}==
            {(pool,episode,rx) for pool in ('P02','P03') for rx in rxs},
            'Development receiver, duplicated unit or wrong episode')


def survival_scores(state,reference,f):
    """Use a common stage evidence tensor for all three competing admission rules."""
    compare_relative = state.readout in ('relative','modulate')
    if not compare_relative and len(state.methods)!=len(reference):
        raise ValueError('Missing reference')
    banks = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
    for j,h in enumerate(state.methods):
        outputs,_,local,_ = wave.infer(state.methods[:j+1],banks[:j+1],f)
        fused = state.waves[j].evaluate(f['observed_iq'])[2]+.5*local
        if not j:
            current = fixed = adaptive = gated = 2.5*outputs['wave']+fused
            continue
        now = .25*outputs['wave']+.75*fused
        if compare_relative:
            current = relative.compare(current,now,'relative')
            if state.readout=='modulate':
                gated = modulate.compare(gated,now,'modulate')
        else:
            if h.version!=reference[j].stage or h.version!=state.frontiers[j].stage:
                raise ValueError('Wrong budget history')
            current = budget.advance(current,now,state.frontiers[j].bias[-1])
            adaptive = budget.advance(adaptive,now,reference[j].bias[-1])
        fixed = prefix.advance(fixed,now,1.,1.)
    features = {k:v for k,v in f.items() if k!='observed_iq'}
    anchor = h.anchor.evaluate(features,f['z_id'],f['teacher_probs'])
    scores = {k:outputs[k] for k in ('wave',*wave.HELD)}
    scores.update(parallel=anchor['parallel' if j else 'B_R'],prefix=fixed)
    if compare_relative:
        scores['relative'] = current
        if state.readout=='modulate':
            scores['modulate'] = gated
    else:
        scores.update(quantile=adaptive,survival=current)
    return scores


def evaluate(state,f):
    h = state.methods[-1]
    if state.readout in ('prefix','quantile'):
        states = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
        combined = prefix.infer(state.methods,states,f)[0]['prefix']
        if state.readout=='quantile':
            pairs = tuple(zip(states,state.frontiers,strict=True))
            adjusted = budget.infer(state.methods,pairs,f)[0]['quantile']
    iq = f.get('observed_iq')
    f = {k:v for k,v in f.items() if k!='observed_iq'}
    values,distance,raw,z = method.infer(state.methods,state.policies,state.corrections,f)
    anchor = h.anchor.evaluate(f,f['z_id'],f['teacher_probs'])
    scores = dict(pressure=values['pressure'],parallel=anchor['parallel' if len(h.names)>6 else 'B_R'])
    if state.readout in ('wave','prefix','quantile'):
        if state.readout in ('prefix','quantile'):
            scores['prefix'] = combined
        if state.readout=='quantile':
            scores['quantile'] = adjusted
        base = scores['pressure']
        if len(h.names)==6:
            scores.update({key:base for key in ('wave_old','wave',*wave.HELD)})
        else:
            _,old,joint,held = state.waves[-1].evaluate(iq)
            scores.update(wave_old=wave.fuse(base,old,True),wave=wave.fuse(base,joint,True),**held)
        return scores
    v = loc.blocks(f)
    for key in loc.HELD:
        scores[key] = h.banks[key].predict(v)[0]@h.held_coef
    return scores


def spectral_scores(state,f):
    banks = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
    method = guard if state.readout=='guard' else spectral
    return method.infer(state.methods,tuple(zip(banks,state.frontiers,strict=True)),f,controls=True)[0]


def previous_controls(root,cfg,u,capsule,spec):
    # Only reference paths. Decision code never reads the control predictions or any query labels.
    folder = task_dir(root.parent/cfg['reference_run'],'S0Q0',u)
    artifact = read(folder/'complete.json')
    require(artifact['seed']==cfg['seed'] and artifact['path']=='S0Q0' and artifact['capsule_id']==capsule
            and artifact['truth_read'] is False and artifact['query_fit'] is False,'Different raw reference row')
    row, = [r for r in artifact['rows'] if r['split_id']==spec['split_id'] and r['n']==spec['new_count']]
    keep = ('spectral','parallel','band_free','subband') if cfg['solver'] in ('witness','cycle') else ('spectral','parallel')
    if cfg['primary']=='coherent':
        keep = ('spectral','parallel','band_free','subband','cycle')
    elif cfg['primary']=='endorse':
        keep = ('spectral','parallel','band_free','subband','cycle','coherent',*coherent.HELD)
    elif cfg['primary']=='periodic':
        keep = ('parallel','cycle','coherent','endorse')
    elif cfg['primary']=='revisit':
        keep = NEIGHBOR_ARMS[1:]
    elif cfg['primary']=='neighbor':
        keep = ALIGN_ARMS[1:]
    elif cfg['primary'] in ('contrast','align'):
        keep = RECONCILE_ARMS[1:]
    elif cfg['primary']=='reconcile':
        keep = ACCORD_ARMS[1:]
    elif cfg['primary'] in ('prism','renew','accord'):
        keep = CONCORD_ARMS[1:]
    elif cfg['primary']=='concord':
        keep = EXCHANGE_ARMS[1:]
    elif cfg['primary']=='exchange':
        keep = REPHASE_ARMS[1:]
    elif cfg['primary']=='rephase':
        keep = ('parallel','cycle','coherent','endorse','periodic','revision')
    elif cfg['primary']=='quorum':
        keep = ('parallel','cycle','coherent','endorse','periodic','revision',*periodic.HELD)
    elif cfg['primary']=='revision':
        keep = ('parallel','cycle','coherent','endorse','periodic',*periodic.HELD)
    return {key:row['files'][key] for key in keep}


def band_scores(state,f,controls=False,*,diagnostics=None):
    banks = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
    if state.readout in ('exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
        use={'concord':concord,'exchange':exchange,'prism':prism,'renew':renew,'accord':renew,'reconcile':renew,'contrast':renew,'align':renew,'neighbor':renew,'revisit':renew}[state.readout]
        return use.infer(state.methods,tuple(zip(banks,state.frontiers,strict=True)),f,
                              controls=controls,diagnostics=diagnostics,
                              **({'primary':state.readout} if use is renew else {}))[0]
    model = {'rephase':rephase,'quorum':quorum,'revision':revision,'periodic':periodic,'endorse':endorse,'coherent':coherent,'cycle':cycle,'witness':witness,'subband':subband}[state.readout]
    return model.infer(state.methods,tuple(zip(banks,state.frontiers,strict=True)),f,controls=controls)[0]


def predict(config,index,path):
    import torch
    cfg,rt,root = context(config)
    check_plan(cfg)
    physical = cfg['primary'] in ('revisit','neighbor','align','contrast','reconcile','accord','renew','prism','concord','exchange','rephase','quorum','revision','periodic','endorse','coherent','cycle','witness','subband','guard','spectral','wave','prefix','quantile','survival','relative','modulate')
    compare_relative = cfg['primary'] in ('relative','modulate')
    compare_budgets = cfg['primary']=='survival'
    reference = []
    require(path in cfg['paths'],'Wrong processing path')
    u = cfg['units'][index]
    out = task_dir(root,path,u)
    out.mkdir(parents=True,exist_ok=False)
    reader,bridge,fixed = _freeze(cfg,rt)
    engine,models = None,[reader]
    if path=='S1Q1':
        from .features import load_G
        engine = load_G(rt,'cuda:0')
        probe = np.random.default_rng(0).normal(size=(2,2,256)).astype(np.float32)
        test = mapping(reader,bridge,engine,list(range(6)),probe,2)
        require(np.isfinite(loc.coordinates(test)).all(),'DURA probe')
        print('DURA_SMOKE_PASS',flush=True)
        models.append(engine.pipeline.model)
    before = [[v.clone() for v in m.state_dict().values()] for m in models]
    cap,capsule = bindings(cfg,rt,u)
    ref = root.parent/u['r42']/'predictions'/u['rx']
    source_classes = read(rt['source_contract'])['classes']
    states,specs,rows,fits = [],[],[],[]
    cut = 0
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        stage = 'C' if n else 'B'
        task = load_task(cap,sid,stage=stage)
        spec = task['split']
        names = spec['registered_classes']
        require(spec['k']==5 and spec['new_count']==n and spec['receiver']==u['rx']
                and spec['support_indices'][:cut]==(specs[-1]['support_indices'] if n else [])
                and (not n or names[:cut//5]==specs[-1]['registered_classes']),'Changed support or classes')
        if not n:
            columns = head_columns(source_classes,names)
        tic = perf_counter()
        f = mapping(reader,bridge,engine,columns,task['support_x'][cut:],5,include_wave=physical)
        feature_s = perf_counter()-tic
        y,ids = task['support_y'][cut:],task['support_ids'][cut:]
        version = cfg['run_id']+'/'+path+'/'+sid
        tic = perf_counter()
        if not n:
            state = Registration.start(names,f,y,ids,path=path,version=version,fixed=fixed,readout=cfg['primary'])
        else:
            state = states[-1].append(names[cut//5:],f,y,ids,version=version)
        fit_s = perf_counter()-tic
        files = [out/f'local-{n}.npz']
        state.methods[-1].save(files[0])
        if n:
            files.extend([out/f'resample-{n}.npz',out/f'pressure-{n}.npz'])
            state.policies[-1].save(files[1])
            state.corrections[-1].save(files[2])
        if physical:
            files.append(out/f'wave-{n}.npz')
            state.waves[-1].save(files[-1])
        if state.readout in ('subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') or (state.readout in ('quantile','survival','spectral','guard') and n):
            prefix_name = 'spectral' if state.readout=='guard' else state.readout
            files.append(out/f'{prefix_name}-{n}.npz')
            state.frontiers[-1].save(files[-1])
        control_fit_s = 0.
        if cfg['solver']=='fresh_periodic':
            tic = perf_counter()
            reference.append(coherent.Bank.fit(state.methods[-1],state.waves[-1]))
            control_fit_s = perf_counter()-tic
        if compare_budgets:
            if n:
                tic = perf_counter()
                baseline = budget.Budget.fit(state.methods,state.waves[-1])
                control_fit_s = perf_counter()-tic
                filename = out/f'quantile-{n}.npz'
                baseline.save(filename)
                reference.append(budget.Budget.load(filename,state.methods[-1]))
            else:
                reference.append(None)
        controls = {'R42':matched(ref,capsule,spec,'R42',path,stage,cfg['seed'])}
        if not n:
            controls['A0'] = matched(ref,capsule,spec,'LocalRidge',path[2:],'A0',cfg['seed'])
        if cfg['solver'] in ('subband','witness','cycle','coherent','replay_coherent',
                             'endorse','replay_endorse','confirm_endorse','periodic','replay_periodic','confirm_periodic',
                             'revisit','fresh_revisit','neighbor','fresh_neighbor','align','fresh_align','contrast','fresh_contrast','reconcile','fresh_reconcile','accord','fresh_accord','renew','fresh_renew','prism','fresh_prism','concord','fresh_concord','exchange','fresh_exchange','rephase','fresh_rephase','quorum','fresh_quorum','revision','replay_revision','confirm_revision','fresh_revision'):
            controls.update(previous_controls(root,cfg,u,capsule,spec))
        rows.append(dict(n=n,split_id=sid,files=controls))
        fits.append(dict(n=n,mode=cfg['primary'],new_rows=len(y),fit_s=fit_s,feature_s_shared=feature_s,
                         bytes=sum(file.stat().st_size for file in files),new_receiver=True,
                         control_fit_s=control_fit_s))
        specs.append(spec)
        states.append(state)
        cut += len(y)
        print('FRESH_REGISTERED',index,n,cut,flush=True)
    # End-to-end B1 cost on one legal support, with no rejection and no query input.
    loaded = Registration.load(out,n=20,readout=cfg['primary'],policy_dir=out,correction_dir=out,wave_dir=out,budget_dir=out)
    single = subset(f,np.array([0]))
    require(np.allclose(loaded.predict_one(single)['scores'],state.predict_one(single)['scores'],
                        atol=1e-8,rtol=0),'Reloaded scores differ')
    elapsed = []
    for _ in range(12):
        torch.cuda.synchronize()
        tic = perf_counter()
        loaded.predict_received(task['support_x'][0],reader=reader,bridge=bridge,engine=engine,
                                source_classes=source_classes)
        torch.cuda.synchronize()
        elapsed.append(1000*(perf_counter()-tic))
    fits[-1].update(b1_support_median_ms=float(np.median(elapsed[2:])),
                    b1_support_p95_ms=float(np.percentile(elapsed[2:],95)))
    write(out/'fits.json',fits)
    union = split_rows(cap,specs[-1])
    bank = np.load(cap/'received.npy',mmap_mode='r')
    pos = np.full(len(bank),-1,np.int64)
    pos[union] = np.arange(len(union))
    tic = perf_counter()
    mapped = mapping(reader,bridge,engine,columns,bank[union],rt['batch_size'],include_wave=physical)
    seconds = perf_counter()-tic
    print('FEATURES',len(union),flush=True)
    tic = perf_counter()
    for state,spec,row in zip(states,specs,rows,strict=True):
        names = spec['registered_classes']
        q = split_rows(cap,spec)
        require((pos[q]>=0).all() and len(q)==spec['query_count'],'Query coverage mismatch')
        table = (REVISIT_ARMS if state.readout=='revisit' else NEIGHBOR_ARMS if state.readout=='neighbor' else ALIGN_ARMS if state.readout=='align' else CONTRAST_ARMS if state.readout=='contrast' else RECONCILE_ARMS if state.readout=='reconcile' else ACCORD_ARMS if state.readout=='accord' else RENEW_ARMS if state.readout=='renew' else PRISM_ARMS if state.readout=='prism' else CONCORD_ARMS if state.readout=='concord' else EXCHANGE_ARMS if state.readout=='exchange' else REPHASE_ARMS if state.readout=='rephase' else QUORUM_ARMS if state.readout=='quorum' else REVISION_ARMS if state.readout=='revision' else PERIODIC_ARMS if state.readout=='periodic' else ENDORSE_ARMS if state.readout=='endorse' else COHERENT_ARMS if state.readout=='coherent' else CYCLE_ARMS if state.readout=='cycle' else WITNESS_ARMS if state.readout=='witness' else SUBBAND_ARMS if state.readout=='subband' else GUARD_ARMS if state.readout=='guard' else SPECTRAL_ARMS if state.readout=='spectral' else MODULATE_ARMS if state.readout=='modulate' else RELATIVE_ARMS if compare_relative else SURVIVAL_ARMS if compare_budgets else QUANTILE_ARMS if state.readout=='quantile' else PREFIX_ARMS
                 if state.readout=='prefix' else WAVE_ARMS if physical else ARMS)
        distances = []
        if state.readout in ('neighbor','revisit'):
            folds=renew.near.exclusions(state.methods[-1],state.waves[-1])
        collect = {a:[] for a in table if a not in row['files']}
        for start in range(0,len(q),rt['decision_batch']):
            batch = subset(mapped,pos[q[start:start+rt['decision_batch']]])
            answers = (band_scores(state,batch,diagnostics=distances,controls=cfg['solver'] in ('confirm_subband','confirm_witness','confirm_cycle','confirm_coherent'))
                       if state.readout in ('subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') else
                       spectral_scores(state,batch) if state.readout in ('spectral','guard') else
                       survival_scores(state,reference[:len(state.methods)],batch)
                       if compare_budgets or compare_relative else evaluate(state,batch))
            if cfg['solver']=='fresh_periodic':
                banks = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
                refs = tuple(zip(banks,reference[:len(banks)],strict=True))
                controls = coherent.infer(state.methods,refs,batch,controls=True)[0]
                answers.update({key:controls[key] for key in ('parallel','cycle','coherent')})
                answers['endorse'] = endorse.infer(state.methods,refs,batch)[0]['endorse']
            if state.readout=='revisit':
                answers.update(renew.revisit.excluded_scores(folds,state.waves[-1].support,batch))
            elif state.readout=='neighbor':
                answers.update(renew.near.excluded_scores(state.methods[-1],folds,batch))
            require(set(answers)==set(collect),'Missing arm')
            if not start:
                one = state.predict_one(subset(batch,np.array([0])))
                require(np.allclose(one['scores'],answers[cfg['primary']][0],rtol=0,atol=1e-8),'Batch drift')
            for arm,scores in answers.items():
                win,old = _decisions(scores,names)
                top = np.argsort(-scores,axis=1,kind='stable')[:,:5]
                collect[arm].append(np.column_stack((win,old,top)).astype(np.int16))
        for arm,blocks in collect.items():
            file = out/f"pred-{arm}-{row['n']}.npz"
            result = np.concatenate(blocks)
            extra = dict(distances=np.concatenate(distances,axis=1),kinds=np.array(renew.NEIGHBOR_DISTANCES if arm in ('neighbor','revisit') else renew.CONTRAST_DISTANCES if arm in ('contrast','align') else renew.DISTANCES if arm in ('renew','accord','reconcile') else prism.DISTANCES if arm=='prism' else exchange.DISTANCES)) if arm in ('exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') else {}
            with file.open('xb') as stream:
                np.savez_compressed(stream,query_indices=q,predicted_indices=result[:,0],
                                    old_restricted_indices=result[:,1],top5=result[:,2:],**extra)
            row['files'][arm] = str(file)
        print('PREDICTED_CONFIRM',index,row['n'],len(q),flush=True)
    for model,frozen in zip(models,before):
        require(all(torch.equal(v,t) for v,t in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen backbone changed')
    write(out/'complete.json',dict(rows=rows,capsule_id=capsule,seed=cfg['seed'],path=path,
          feature_s=seconds,decision_s=perf_counter()-tic,peak_bytes=torch.cuda.max_memory_reserved(),
          truth_read=False,query_fit=False))
