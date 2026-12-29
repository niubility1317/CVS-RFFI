"""Separate processes produce either membership scores or identity nominations, never both."""
import os
import sys
from time import perf_counter

import numpy as np

from experiments.pamf_phase2_practical.io import read,require,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime,_freeze
from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features,_restore,head_columns,subset
from experiments.pamf_phase2_practical.features import load_G
from .predict import check,take


def run(path,config):
    import torch
    cfg,rt,root = runtime(config)
    is_gate = path=='osr'
    named=is_gate and cfg.get('named_verification',False)
    calibrated = cfg['verifier']=='calibration'
    reuse = calibrated or cfg['verifier'] in ('admission','order','removal','endpoint','revocation','handover')
    propensity = cfg['verifier'] in ('template_exposure','local_exposure','reciprocal_review','conditional_recovery')
    versioned = propensity or cfg['verifier']=='versioned_admission'
    day = cfg['verifier']=='day_subspace'
    guard = cfg['verifier']=='identity_guard'
    family = cfg['verifier']=='family_agreement'
    screening = cfg['verifier'] in ('witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive')
    bilinear = screening or cfg['verifier'] in ('branch_correlation','paired_clean')
    fresh_band = cfg.get('predictive_model') in ('band_span','band_growth','partial_identity','field_projector','temporal_gram','angular_depth','local_activation','phase_anchor','six_response','named_scatter','named_dc','named_dc_split','named_hull','named_neighbor','named_library','named_shuffle','named_repeat','named_quality','named_nuisance','named_boundary','named_taper','named_radius','named_plane','named_projected','named_vote','named_sensitivity','named_ground','named_spread')
    if fresh_band:
        screening=False
    orbit = bilinear or cfg['verifier']=='orbit_kernel'
    registration = orbit or family or day or guard or versioned or cfg['verifier']=='registration_wccn'
    twins = cfg['verifier']=='twins'
    calendar = calibrated or cfg['verifier']=='calendar'
    spectral = registration or reuse or twins or calendar or cfg['verifier'] in ('spectral','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','precision')
    require((spectral and is_gate) or (cfg['verifier']=='standalone' and path in ['osr',*cfg['paths']]),'Unexpected job')
    if is_gate:
        if reuse:
            if calibrated:
                from .calibration import Membership,SPACE,ARMS,Extract
            elif cfg['verifier']=='endpoint':
                from .endpoint import Membership,SPACE,ARMS,extract
            elif cfg['verifier']=='removal':
                from .removal import Membership,SPACE,ARMS,extract
            elif cfg['verifier']=='order':
                from .order import Membership,SPACE,ARMS,extract
            elif cfg['verifier']=='handover':
                from .handover import Membership,SPACE,ARMS,extract
            elif cfg['verifier']=='revocation':
                from .revocation import Membership,SPACE,ARMS,extract
            else:
                from .admission import Membership,SPACE,ARMS,extract
            cache = root.parent/cfg['calendar_ref' if calibrated else 'spectral_ref']
            frozen = read(cache/'osr/complete.json')
            require(frozen['module']==SPACE and frozen['path']=='osr' and not frozen['truth_read']
                    and not frozen['query_fit'] and frozen['parent']==cfg['parent']
                    and frozen['model_seed']==cfg['seed'],'Mismatch in prior independent evidence')
        elif calendar:
            from .calendar import Membership,SPACE,ARMS,Extract
        elif twins:
            from .twins import Membership,SPACE,ARMS,Extract
        elif cfg['verifier']=='precision':
            from .precision import Membership,SPACE,ARMS,Extract
        elif fresh_band:
            from .device_predictive import resolve
            model=resolve(cfg)
            Membership,SPACE,ARMS=model.Membership,model.SPACE,model.ARMS
            encode=model.encode
            extract=model.Extract(root/'deploy','cuda:0') if cfg['predictive_model'] in ('named_ground','named_spread') else model.extract
        elif screening:
            if cfg['verifier']=='device_predictive':
                from .device_predictive import resolve
                model=resolve(cfg)
                Membership,SPACE,ARMS=model.Membership,model.SPACE,model.ARMS
                extract,encode,cached_replay=model.extract,model.encode,model.cached_replay
            elif cfg['verifier']=='pair_interaction':
                from .pair_interaction import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='support_influence':
                from .support_influence import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='cohort_offset':
                from .cohort_offset import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='cohort_preference':
                from .cohort_preference import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='cohort_agreement':
                from .cohort_agreement import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='transfer_strength':
                from .transfer_strength import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='crossed_strength':
                from .crossed_strength import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='identity_mixture':
                from .identity_mixture import Membership,SPACE,ARMS,extract,encode,cached_replay
            elif cfg['verifier']=='gallery_projection':
                from .gallery_projection import Membership,SPACE,ARMS,extract,encode,cached_replay
            else:
                from .witness_persistence import Membership,SPACE,ARMS,extract,encode,cached_replay
            frozen=read(root.parent/cfg['branch_ref']/'osr/complete.json')
            require(frozen['module']==SPACE and frozen['path']=='osr' and not frozen['truth_read']
                    and not frozen['query_fit'] and frozen['parent']==cfg['parent']
                    and frozen['model_seed']==cfg['seed'],'Wrong frozen branch features')
        elif cfg['verifier']=='paired_clean':
            from .cohort_offset import Membership,SPACE,ARMS,extract,encode
        elif bilinear:
            from .branch_correlation import Membership,SPACE,ARMS,extract,encode
        elif orbit:
            from .orbit_kernel import Membership,SPACE,ARMS,extract,encode
        elif family:
            from .family_agreement import Membership,SPACE,ARMS,extract
        elif guard:
            from .identity_guard import Membership,SPACE,ARMS,extract,summary as read_day
        elif day:
            from .day_subspace import Membership,SPACE,ARMS,extract,summarize
        elif propensity:
            if cfg['verifier']=='conditional_recovery':
                from .conditional_recovery import Membership,SPACE,ARMS,extract,cached_evidence
            elif cfg['verifier']=='reciprocal_review':
                from .reciprocal_review import Membership,SPACE,ARMS,extract,cached_evidence
            elif cfg['verifier']=='local_exposure':
                from .local_exposure import Membership,SPACE,ARMS,extract,cached_evidence
            else:
                from .template_exposure import Membership,SPACE,ARMS,extract,cached_evidence
            frozen = read(root.parent/cfg['axis_ref']/'osr/complete.json')
            require(frozen['module']==SPACE and frozen['path']=='osr' and not frozen['truth_read']
                    and not frozen['query_fit'] and frozen['parent']==cfg['parent']
                    and frozen['model_seed']==cfg['seed'],'Wrong blind r47 evidence')
        elif versioned:
            from .versioned_admission import Membership,SPACE,ARMS,extract,cached_evidence
            frozen = read(root.parent/cfg['wccn_ref']/'osr/complete.json')
            require(frozen['module']==SPACE and frozen['path']=='osr' and not frozen['truth_read']
                    and not frozen['query_fit'] and frozen['parent']==cfg['parent']
                    and frozen['model_seed']==cfg['seed'],'Incompatible prior evidence')
        elif registration:
            from .registration_wccn import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='axis_transfer':
            from .axis_transfer import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='cycle_pair':
            from .cycle_pair import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='mirror':
            from .mirror import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='replicates':
            from .replicates import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='slope':
            from .slope import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='signature':
            from .signature import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='conditional':
            from .conditional import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='competition':
            from .competition import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='support_transfer':
            from .support_transfer import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='crossfield':
            from .crossfield import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='ranking':
            from .ranking import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='profile':
            from .profile import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='relative':
            from .relative import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='tangent':
            from .tangent import Membership,SPACE,ARMS,extract
        elif cfg['verifier']=='window':
            from .window import Membership,SPACE,ARMS,extract
        elif spectral:
            from .spectral import Membership,SPACE,ARMS,extract
        else:
            from .portable import Membership,SPACE,ARMS
            from .fusion import extract
        folder = (root.parent/cfg['axis_ref'] if registration else cache if reuse else root if spectral else root.parent/cfg['fusion_ref'])/'source-paired'
        t = read(folder/'frozen.json')
        require(t['model']==('axis_transfer' if registration else 'calendar' if calibrated else cfg['verifier'] if cfg['verifier'] in ('window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','precision','twins','calendar') else 'spectral' if spectral else 'fusion') and t['path']=='paired' and t['parent']==cfg['parent']
                and t['source']==cfg['source_bank'] and t['seed']==cfg['pair_seed']
                and not t['OE_TX_read'] and t['target_reads']==t['query_reads']==0 and t['OE_rows']==(1728 if twins else 0)
                and t['holdout_rx_index']==8 and t['fit_probes']==6912,'Invalid frozen membership basis')
        if cfg['verifier']=='precision':
            info = t['encoder_training']
            require(info['training_receivers']==[1,3,4,6] and info['crossfit']==4 and info['rows']==1728,
                    'Unexpected metric input scope')
            extract = Extract(folder)
        if twins or calendar:
            info = t['encoder_training']
            require(info['seed']==cfg['twin_seed'] and info['epochs']==cfg['twin_epochs'] and
                    info['steps']==12*cfg['twin_epochs'],'Wrong twin training schedule')
            extract = Extract(folder)
        with np.load(folder/'basis.npz',allow_pickle=False) as f:
            if registration:
                require(set(f.files)=={'table'},'Expected a frozen parameter table only')
            params = dict(f)
        if guard:
            params.update(read_day(root.parent/cfg['day_ref']/'day_axes.npz',cfg['seed']))
        if day:
            summary = summarize(root.parent/cfg['precision_ref']/'source-paired',cfg)
            with (root/'day_axes.npz').open('xb') as f:
                np.savez_compressed(f,space=SPACE,seed=cfg['seed'],**summary)
            params.update(summary)
            print('DAY_AXES',sum(x.nbytes for x in summary.values()),(root/'day_axes.npz').stat().st_size,flush=True)
    else:
        from .r17_adapter import R17B,VERSION
        require(cfg['r17b_commit']==VERSION,'Unexpected R17B version')
    out = root/path
    out.mkdir()
    print('WORKER',os.getpid(),os.getcwd(),os.environ['CUDA_VISIBLE_DEVICES'],path,flush=True)
    reader,bridge,fixed = _freeze(cfg,rt)
    engine = load_G(rt,'cuda:0') if path!='raw' else None
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def encoder(iq,restored):
        if orbit:
            f,z = encode(reader,iq,'cuda:0',cfg['batch'])
            return bridge.transform(f,restored=restored,old_columns=columns),f,z
        f,_ = orbit_features(reader,iq,'cuda:0',cfg['batch'],True)
        return bridge.transform(f,restored=restored,old_columns=columns),f
    def mapping(iq):
        if is_gate:
            return extract(iq.copy(),_restore(engine,iq,'cuda:0',cfg['batch'],True),encoder)
        if engine is not None:
            iq = _restore(engine,iq,'cuda:0',cfg['batch'],True)
        return encoder(iq,engine is not None)[0]
    probe = np.random.default_rng(90).normal(size=(2,2,256)).astype('f')
    smoke = mapping(probe)
    require(np.isfinite(smoke if is_gate else smoke['teacher_probs']).all(),'Path smoke failed')
    print('PATH_SMOKE_PASS',path,flush=True)
    cap = root.parent/cfg['reference_run']/'capsule'
    if 'aligned_run' in cfg:
        cap = root.parent/cfg['aligned_run']/'open_capsule'
    check(read(cap/'manifest.json'),cfg)
    ids,names,records = [],[],[]
    qids = state = None
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as batch:
            added,tx,iq = take(batch,cfg,sid,len(names),n,ids)
            y = batch['y']
        ids.extend(added)
        names.extend(tx)
        require(names[:6]==rt['old_classes'] and len(set(names))==n,'Registration order mismatch')
        t0 = perf_counter()
        if reuse:
            with np.load(cache/'osr'/f'state-{n}.npz',allow_pickle=False) as frozen:
                require(str(frozen['space'])==SPACE and names==frozen['names'].tolist()
                        and ids==frozen['ids'].tolist() and np.array_equal(params['table'],frozen['table']),
                        'Unmatched support snapshot')
                f = frozen['support'][-len(tx):]
        else:
            f = mapping(iq)
        t1 = perf_counter()
        if is_gate:
            state = Membership.register(tx,added,f.reshape(len(tx),5,Membership.depth,320),state,
                                        params if state is None else None,space=SPACE)
        else:
            state = R17B.register(tx,added,f,y,fixed,path,state)
        t2 = perf_counter()
        file = out/f'state-{n}.npz'
        state.save(file)
        if is_gate:
            state = Membership.load(file)
        timings = []
        for _ in range(12):
            t = perf_counter()
            one = mapping(probe[:1])
            if named:
                decision=state.verify_claim(one[0],names[0],space=SPACE)
            elif is_gate:
                decision = state.verify_one(one[0],space=SPACE,arm=cfg['arm']) if cfg.get('paired_clean') else state.verify_one(one[0],space=SPACE)
            else:
                decision = state.predict(one)[0]
            torch.cuda.synchronize()
            timings.append(1000*(perf_counter()-t))
        if is_gate:
            if named:
                decision=state.verify_one(one[0],space=SPACE)
            for name in names:
                a = state.attach(decision,name)
                require((a['margin'],a['accepted'])==(decision['margin'],decision['accepted']),
                        'Candidate affected standalone decision')
        else:
            require(np.isfinite(decision).all() and decision.shape==(1,n),'Invalid R17B single output')
        print('FROZEN',path,n,round(t2-t0,3),flush=True)
        if qids is None:
            with np.load(cap/'query.npz',allow_pickle=False) as q:
                require(set(q)=={'ids','iq'},'Unexpected query field')
                qids = q['ids']
                require(len(set(qids))==len(qids)==len(q['iq']),'Repeated query ID')
                tic = perf_counter()
                if screening or versioned:
                    require(len(qids)==1728,'Wrong blinded panel')
                elif cfg['verifier'] in ('cycle_pair','axis_transfer','registration_wccn','day_subspace','identity_guard','family_agreement'):
                    from .cycle_pair import cached,cached_prefix
                    parent = root.parent/cfg['mirror_ref']
                    meta = read(parent/'osr/complete.json')
                    require(meta['module']=='pamf-f0-2701-r69-stf-mirror-v1'
                            and meta['model_seed']==cfg['seed'] and meta['parent']==cfg['parent']
                            and not meta['truth_read'] and not meta['query_fit'], 'Wrong frozen prediction inputs')
                    if registration or cfg['verifier']=='axis_transfer':
                        qfeat = cached_prefix(parent/'prediction-input','query',qids)
                    else:
                        raw = q['iq']
                        restored = _restore(engine,raw,'cuda:0',cfg['batch'],True)
                        qfeat = cached(parent/'prediction-input','query',qids,raw,restored)
                elif not reuse:
                    qfeat = mapping(q['iq'])
                    if cfg['verifier']=='mirror':
                        from .mirror import save_frontend
                        save_frontend(root, 'query', qfeat, qids)
                seconds = perf_counter()-tic
        require(not set(qids)&set(ids),'Query and support overlap')
        t = perf_counter()
        if is_gate:
            if fresh_band:
                parts=[state.gate.full(qfeat[i:i+128]) for i in range(0,len(qids),128)]
                s,h,witness,predictive=[np.concatenate(v) for v in zip(*parts)]
            elif cfg['verifier']=='device_predictive':
                s,h,witness,predictive=cached_replay(root,cfg,state,qids)
            elif cfg['verifier']=='support_influence':
                s,h,witness,support_effects=cached_replay(root,cfg,state,qids)
            elif screening:
                s,h,witness=cached_replay(root,cfg,state,qids)
            elif versioned:
                s,h = cached_evidence(root,cfg,state,qids)
            elif reuse:
                with np.load(cache/'osr'/f'pred-{n}.npz',allow_pickle=False) as ref:
                    require(str(ref['space'])==SPACE and np.array_equal(ref['ids'],qids)
                            and str(ref['split'])==sid and ref['names'].tolist()==names,
                            'Mismatched frozen per-record evidence')
                    if calibrated:
                        require(ref['arms'].tolist()[::2]==['quartet','calendar_only','same_day','cross_day'],
                                'Unexpected calendar evidence order')
                        raw = ref['evidence'].reshape(len(qids),4,n).transpose(1,0,2)
                        s,h = state.gate.margins(raw)
                    else:
                        before,after = ref['evidence'][:,:n],ref['evidence'][:,3*n:4*n]
                        s,h = state.gate.margins(before,after),np.column_stack((before,after))
            else:
                if bilinear:
                    parts=[state.gate.trace(qfeat[i:i+128]) for i in range(0,len(qids),128)]
                    s,h,witness=[np.concatenate(v) for v in zip(*parts)]
                else:
                    parts = [state.scores(qfeat[i:i+128],space=SPACE) for i in range(0,len(qids),128)]
                    s,h = [np.concatenate(v) for v in zip(*parts)]
            require(s.shape==(len(qids),len(ARMS)) and np.isfinite(s).all(),'Unusable scores')
            payload = dict(arms=ARMS,score=s,evidence=h,space=SPACE)
            if bilinear:
                payload['witness']=witness
            if cfg['verifier']=='support_influence':
                payload['support_effects']=support_effects
            if cfg['verifier']=='device_predictive':
                payload['predictive']=predictive
                if named:
                    payload.update(arms=state.arms,claims=state.table(s,predictive))
        else:
            parts = [state.predict(subset(qfeat,slice(i,i+128))) for i in range(0,len(qids),128)]
            z,h = [np.concatenate(v) for v in list(zip(*parts))[:2]]
            require(z.shape==h.shape==(len(qids),n) and np.isfinite(z).all() and np.isfinite(h).all(),
                    'Unusable R17B scores')
            payload = dict(y=z.argmax(1),logits=z,raw_scores=h,version=VERSION,arm='full' if n>6 else 'B_R')
            if n>6:
                payload['valid'] = np.concatenate([v[2] for v in parts])
        elapsed = perf_counter()-t
        prefix='choices' if named else 'pred'
        with (out/f'{prefix}-{n}.npz').open('xb') as file_out:
            np.savez(file_out,ids=qids,names=names,split=sid,**payload)
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=t1-t0,
          evidence_reused=reuse or versioned or screening,fit_s=t2-t1,state_bytes=file.stat().st_size,b1_median_ms=float(np.median(timings[2:])),
          b1_p95_ms=float(np.quantile(timings[2:],.95)),query_features_s=seconds if not records else 0.,
          decision_s=elapsed,query_count=len(qids),peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))
        print('PREDICTED',path,n,len(qids),records[-1]['peak_cuda_mib'],flush=True)
    write(out/'complete.json',dict(path=path,records=records,query_fit=False,truth_read=False,
          model_seed=cfg['seed'],parent=cfg['parent'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          module=SPACE if is_gate else VERSION))


if __name__=='__main__':
    run(*sys.argv[1:])
