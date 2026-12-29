"""Confirm frozen arrival corrections on the R105 physical pools and support states."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import scalr_cross_pool as prior, scalr_dual as dual, scalr_transfer_run as src
from .milkr.scalr_corroboration import Guarded, witnesses, rerank, preserve
from .milkr.scalr_background import Background
from .milkr.scalr_spectral_domain import SpectralDomain
from .milkr.scalr_originals import Originals,variants
from .milkr.scalr_subband import gram
from .milkr.scalr_wave import project
from .milkr.scalr_prefix_evidence import PrefixEvidence,review_cases,restore,decisions
from .milkr.scalr_paired_metric import views
from .milkr.scalr_pool_steer import add_evidence
from .milkr.scalr_stacking import apply
from .milkr.scalr_trust import combine
from .milkr.prior_fusion import head_columns
from .scalr_paired_handoff import load
from .scalr_shared_run import context
from .io import read,write,require
from .r42_suite_worker import _decisions


MODULE = 'experiments.pamf_phase2_practical.scalr_cross_guarded'
SOURCE = '20261230-phase2-scalr-cross-pool-wisig-s2026092702-r105'
EXTRA = ('guard_direct','guard_free','guarded')
ALL = (*prior.ARMS,*EXTRA)
MORE = ('bg_direct','bg_initial','bg_release','bg_no_return','bg_local','bg_joint',
        'background','bg_before0','bg_after0','bg_before1','bg_after1')


SPECTRAL = ('sd_direct','sd_initial','sd_calibration','sd_order','sd_guard','sd_uniform',
            'spectral_domain','sd_before0','sd_after0','sd_before1','sd_after1')
SCORE_SOURCE = '20261230-phase2-scalr-cross-background-wisig-s2026092702-r110'


REVIEW = ('pe_direct','pe_initial','pe_history','pe_no_prior','pe_narrow','pe_wide','prefix_evidence')
PREFIX_SOURCE = '20261230-phase2-scalr-cross-spectral-wisig-s2026092702-r113'


ORIGINALS = ('orig_direct','orig_inside','orig_only','orig_wide','orig_single','orig_band','originals')
ORIGINAL_SOURCE = '20261230-phase2-scalr-cross-prefix-wisig-s2026092702-r115'


def check(cfg):
    if cfg['solver']=='cross_originals':
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_cross_prefix_20261230.json')
        check(prev)
        require(cfg['primary']=='originals' and cfg['original_source']==ORIGINAL_SOURCE==prev['run_id']
                and cfg['arms']==list((*ALL,*MORE,*SPECTRAL,*REVIEW,*ORIGINALS)) and
                all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','primary','arms')),
                'Wrong original evidence transfer')
        return
    if cfg['solver']=='cross_prefix_evidence':
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_cross_spectral_20261230.json')
        check(prev)
        require(cfg['primary']=='prefix_evidence' and cfg['prefix_source']==PREFIX_SOURCE==prev['run_id']
                and cfg['arms']==list((*ALL,*MORE,*SPECTRAL,*REVIEW)) and
                all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','primary','arms')),
                'Wrong historical evidence transfer')
        return
    if cfg['solver']=='cross_spectral_domain':
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_cross_background_20261230.json')
        check(prev)
        require(cfg['primary']=='spectral_domain' and cfg['scores_from']==SCORE_SOURCE==prev['run_id']
                and cfg['arms']==list((*ALL,*MORE,*SPECTRAL)) and
                all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','primary','arms')),
                'Wrong spectral transfer')
        return
    if cfg['solver']=='cross_background':
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_cross_guarded_20261230.json')
        check(prev)
        require(cfg['primary']=='background' and cfg['arms']==list((*ALL,*MORE)) and
                all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','primary','arms')),
                'Incorrect background confirmation')
        return
    reference = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_cross_pool_20261230.json')
    prior.check(reference)
    require(cfg['reference']==SOURCE==reference['run_id'] and cfg['solver']=='cross_guarded' and
            cfg['paths']==['CONFIRM'] and cfg['arms']==list(ALL) and cfg['primary']=='guarded' and
            all(cfg[k]==reference[k] for k in ('parent','parent_commit','seed','source_data','aligned',
                          'recipe','shots','sessions','alignment','units','gate')), 'Unmatched panel')


def registration(cfg,rt,root,u,cap,srcdir,dest,rule):
    states = []
    seen,names = [],[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        start = perf_counter()
        model = load(srcdir,srcdir,n=n,split_id=sid,steering_dir=srcdir,continuity_dir=srcdir,
                     trust_dir=srcdir,stack_dir=srcdir,memory_dir=srcdir)
        h = model.pair.raw.methods[-1]
        spec = read(cap/'splits'/(sid+'.json'))
        require(spec['protocol_schema']=='p2_min_v1' and spec['phase2_data_status']=='VALIDATED_ONCE'
                and spec['split_id']==sid and spec['capsule_id']==u['capsule_id'] and spec['k']==5
                and spec['new_count']==n and spec['registered_classes']==list(h.names), 'Wrong source split')
        ids = np.load(cap/'ids.npy',mmap_mode='r',allow_pickle=False)[spec['support_indices']]
        require(np.array_equal(h.ids,ids) and list(h.names[:6])==rt['old_classes'] and h.fixed==rule
                and np.array_equal(ids[:len(seen)],seen) and list(h.names[:len(names)])==names,
                'Wrong order or receiver state')
        seen,names = list(h.ids), list(h.names)
        elapsed = perf_counter()-start
        start = perf_counter()
        kind = {'background':Background,'spectral_domain':SpectralDomain,'guarded':Guarded,
                'prefix_evidence':PrefixEvidence,'originals':Originals}[cfg['primary']]
        obj = kind.fit(model)
        extra = perf_counter()-start
        dst = dest/f'{obj.primary}-{n}.npz'
        obj.save(dst)
        obj = kind.load(dst,model)
        row = dict(n=n,sid=sid,load_s=elapsed,fit_s=extra,state_bytes=dst.stat().st_size)
        states.append((row,obj))
        print('REGISTERED',u['pool'],u['rx'],n,len(seen),flush=True)
    return states


def parent_scores(old,a,b,*,with_views=False):
    stack = old.previous
    trust = stack.previous
    continuity = trust.previous
    angular = continuity.previous
    tr = angular.parent
    x,r,p = views(a,b)
    early,_ = tr.predict(a,b)
    angle = angular.spaces['joint'].evidence(x)
    inc = dict(s_raw=early['raw'],s_pagr=early['pagr'],
               s_steer=add_evidence(early['transfer'],angle),
               s_ac_direct=add_evidence(early['direct'],angle))
    arms,_ = continuity.evaluate(x,r,p,inc)
    result = combine(arms['native'],arms['continuity'],trust.weight)
    paired = apply(result,stack.weight,early['raw'],early['pagr'])
    direct = apply(arms['native'],stack.direct,early['raw'])
    memory,_ = old.evaluate(a,b,paired,direct,arms['continuity'],arms['native'])
    if with_views:
        return dict(paired=memory['memory'],direct=memory['mem_direct'],raw=early['raw'],pagr=early['pagr'])
    return memory['memory'],memory['mem_direct']


def active_rows(local,joint,single,prev,control):
    """If the witness is absent or already wins, the prior name is unchanged."""
    i = local[:,6:].argmax(1)+6
    p = joint[:,6:].argmax(1)+6
    d = single[:,6:].argmax(1)+6
    return ((i==p)&(p!=prev)) | ((i==d)&(d!=control))


def replay_background(obj,a,b,previous,names):
    spectral = isinstance(obj,SpectralDomain)
    left,right = ((previous['s_memory'],previous['s_mem_direct']) if spectral
                  else parent_scores(obj.previous,a,b))
    for tag,score in [('memory',left),('mem_direct',right)]:
        full,old = _decisions(score,names)
        require(np.array_equal(previous[tag],full) and np.array_equal(previous['old_'+tag],old),
                'Mismatched R104 parent')
        if len(names)>6:
            require(np.array_equal(previous['new_'+tag],_decisions(score[:,6:],names[6:])[0]+6),
                    'Mismatched R104 arrival')
    values,extra = obj.evaluate(a,b,left,right)
    out = {}
    for tag in ((*EXTRA,*MORE,*SPECTRAL) if spectral else (*EXTRA,*MORE)):
        source = tag[3:] if tag.startswith(('bg_before','bg_after')) else tag
        z = values[source]
        out[tag],out['old_'+tag] = _decisions(z,names)
        if len(names)>6:
            out['new_'+tag] = _decisions(z[:,6:],names[6:])[0]+6
    if spectral:
        for key in ('background','bg_direct','guarded','guard_direct'):
            require(np.array_equal(previous[key],out[key]),'Frozen R110 winner changed')
        out['s_spectral_domain'] = values['spectral_domain']
        out['s_sd_direct'] = values['sd_direct']
        out['whitened_z'] = extra['whitened_z']
    for k,z in [('memory',left),('mem_direct',right),
                ('background',values['background']),('bg_direct',values['bg_direct'])]:
        out['s_'+k] = z
    for k in ('subband_z','paired_z','direct_z'):
        out[k] = extra[k]
    return out,len(left)


def replay(obj,a,b,previous,names):
    if isinstance(obj,Background):
        return replay_background(obj,a,b,previous,names)
    local,paired,native = witnesses(obj.support,obj.previous.pair.raw.methods[-1].y,a,b)
    out = {}
    for key in EXTRA:
        source = 'mem_direct' if key=='guard_direct' else 'memory'
        for prefix in ('','old_','new_'):
            if prefix+source in previous:
                out[prefix+key] = previous[prefix+source].copy()
    if len(names)==6:
        return out,0
    need = active_rows(local,paired,native,previous['new_memory'],previous['new_mem_direct'])
    if not need.any():
        return out,0
    x,y = [{k:v[need] for k,v in side.items()} for side in (a,b)]
    left,right = parent_scores(obj.previous,x,y)
    for source,values in [('memory',left),('mem_direct',right)]:
        require(np.array_equal(_decisions(values,names)[0],previous[source][need])
                and np.array_equal(_decisions(values[:,6:],names[6:])[0]+6,previous['new_'+source][need]),
                'Parent did not reproduce its decisions')
    for key in EXTRA:
        ordinary = key=='guard_direct'
        score = rerank(right if ordinary else left,local[need],(native if ordinary else paired)[need],
                       scale=.5)
        if key!='guard_free':
            score = preserve(right if ordinary else left,score,obj.previous.cut)
        picked,old = _decisions(score,names)
        require(np.array_equal(picked<6,out[key][need]<6) and np.array_equal(old,out['old_'+key][need]),
                'Cross-group update')
        cut = obj.previous.cut
        if key!='guard_free' and cut>6:
            prior_name = out[key][need]
            require((picked[(prior_name>=6)&(prior_name<cut)]<cut).all(),
                    'Protected historical arrival lost to new cohort')
        out[key][need] = picked
        out['new_'+key][need] = _decisions(score[:,6:],names[6:])[0]+6
    return out,int(need.sum())


def sparse_review(model,iq,reference,mapper):
    """Re-evaluate earlier rosters on only those current packets that can change."""
    scores=reference['s_spectral_domain']
    native=reference['s_sd_direct']
    local=np.concatenate([gram(project(iq[j:j+256]),model.support[0])[0].reshape(
                           len(iq[j:j+256]),scores.shape[1],-1).max(2) for j in range(0,len(iq),256)])
    x,y=[review_cases(v,local,reference['whitened_z'],reference[k],model.previous.cut)
         for v,k in ((scores,'paired_z'),(native,'direct_z'))]
    active=x[2]|x[3]|y[2]|(y[3]&(y[4]<.5))
    first,old,d0,d1=[np.full(len(iq),-1,int) for _ in range(4)]
    if active.any():
        a,b=mapper(iq[active])
        first[active],d0[active]=decisions(model.previous.pair,a,b,1,x[2][active],y[2][active])
        old[active],d1[active]=decisions(model.previous.pair,a,b,-1,x[3][active],(y[3]&(y[4]<.5))[active])
    out=dict(prefix_evidence=restore(scores,x,first,old),pe_direct=restore(native,y,d0,d1),
             pe_initial=restore(scores,x,first,old,width=0.),pe_history=restore(scores,x,first,old,enable_old=False),
             pe_no_prior=restore(scores,x,first,old,unverified=True),pe_narrow=restore(scores,x,first,old,width=.25),
             pe_wide=restore(scores,x,first,old,width=.75))
    return out,first,old,int(active.sum())


def review_frozen(cfg,rt,root,u,cap,dest,states,reader,bridge,net,before):
    import torch
    source=root.parent/cfg['prefix_source']
    require(read(source/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Snapshot not frozen')
    cache=prior.leaf(source,u)
    info=read(cache/'complete.json')
    require(info['seed']==cfg['seed'] and info['model']==cfg['aligned'] and
            info['capsule_id']==u['capsule_id'] and not info['query_fit'] and not info['truth_read'],
            'Mismatched frozen prefix')
    raw=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)
    cols=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def mapper(iq):
        return dual.mapped(reader,bridge,net,cols,iq,rt['batch_size'])
    rows=[]
    for row,model in states:
        n,sid=row['n'],row['sid']
        names=model.previous.pair.raw.methods[-1].names
        ids=src.query_ids(cap,u,sid)
        start=perf_counter()
        with np.load(cache/f'pred-{n}.npz',allow_pickle=False) as z:
            require(str(z['sid'])==sid and np.array_equal(z['names'],names) and
                    np.array_equal(z['ids'],ids),'Wrong R113 packet')
            reference={k:z[k] for k in ('s_spectral_domain','s_sd_direct','whitened_z','paired_z','direct_z')}
            arr={t+k:z[t+k] for t in (('','old_','new_') if n else ('','old_')) for k in (*ALL,*MORE,*SPECTRAL)}
            rho=z['coherence']
        for key in ('spectral_domain','sd_direct'):
            require(np.array_equal(_decisions(reference['s_'+key],names)[0],arr[key]),
                    'R113 scores do not reproduce the R113 name')
        iq=raw[ids]
        outcome,v0,v1,used=sparse_review(model,iq,reference,mapper)
        for tag,score in outcome.items():
            arr[tag],arr['old_'+tag]=_decisions(score,names)
            if n:
                arr['new_'+tag]=_decisions(score[:,6:],names[6:])[0]+6
            prev=arr['sd_direct' if tag=='pe_direct' else 'spectral_domain']
            require(np.array_equal(arr[tag][prev<6],prev[prev<6]),'Protected originals changed')
        changed=arr['prefix_evidence']!=arr['spectral_domain']
        reviewed=(v0>=0)|(v1>=0)
        require(not (changed&~reviewed).any(),'Changed a non-reviewed packet')
        row.update(rescored=used,review_old=int((v0>=0).sum()),review_history=int((v1>=0).sum()),
                   switched_prior=int(changed.sum()),switches=int((arr['prefix_evidence']!=arr['memory']).sum()),
                   returned=int(((arr['guarded']>=6)&(arr['prefix_evidence']<6)).sum()),
                   count=len(ids),decision_s=perf_counter()-start)
        pick=next((int(np.flatnonzero(v)[0]) for v in (changed,reviewed) if v.any()),0)
        one=mapper(iq[pick:pick+1])
        tick=perf_counter()
        result=model.predict_one(*one)
        row['one_s']=perf_counter()-tick
        for key,tag in [('scores','prefix_evidence'),('direct','pe_direct')]:
            score=result[key][None]
            require(_decisions(score,names)[0][0]==arr[tag][pick],'Single packet final mismatch')
            if n:
                require(_decisions(score[:,6:],names[6:])[0][0]+6==arr['new_'+tag][pick],
                        'Single packet arrival mismatch')
        require(result['initial_vote']==v0[pick] and result['prior_vote']==v1[pick],
                'Earlier roster prediction mismatch')
        with (dest/f'pred-{n}.npz').open('xb') as f:
            np.savez_compressed(f,ids=ids,sid=sid,names=names,coherence=rho,
                                s_prefix_evidence=outcome['prefix_evidence'],s_pe_direct=outcome['pe_direct'],
                                initial_vote=v0,prior_vote=v1,**arr)
        rows.append(row)
        print('PREDICTED',u['pool'],u['rx'],n,len(ids),used,int(changed.sum()),flush=True)
    for model,frozen in zip((reader,net),before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen front end changed')
    write(dest/'complete.json',dict(rows=rows,query_s=0.,capsule_id=u['capsule_id'],model=cfg['aligned'],
          seed=cfg['seed'],truth_read=False,query_fit=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def replay_originals(model,a,b,previous,names):
    full,native = previous['s_prefix_evidence'],previous['s_pe_direct']
    for matrix,key in ((full,'prefix_evidence'),(native,'pe_direct')):
        require(np.array_equal(_decisions(matrix,names)[0],previous[key]),
                'R115 nomination mismatch')
    h = model.previous.pair.raw.methods[-1]
    local,paired,direct = witnesses(model.support,h.y,a,b)
    scores = variants(full,native,local,paired,direct)
    arr = dict(s_originals=scores['originals'],s_orig_direct=scores['orig_direct'],
               subband_peak=local,paired_match=paired,direct_match=direct,
               s_prefix_evidence=full,s_pe_direct=native)
    for key,v in scores.items():
        arr[key],arr['old_'+key] = _decisions(v,names)
        if len(names)>6:
            arr['new_'+key] = _decisions(v[:,6:],names[6:])[0]+6
    return arr,len(full)


def check_originals(z,key,n):
    parent = 'pe_direct' if key=='orig_direct' else 'prefix_evidence'
    prev,final = z[parent],z[key]
    require(final.shape==prev.shape and ((final>=0)&(final<n+6)).all() and
            ((final<6)|(final==prev)).all(),'Wrong new nomination')
    if key=='orig_inside':
        require(np.array_equal(final<6,prev<6),'Internal correction changed group')
    if key=='orig_only':
        require(np.array_equal(z['old_'+key],z['old_'+parent]),'Only-return changed rank')
    if n:
        require(np.array_equal(z['new_'+key],z['new_'+parent]),'New order changed')


def predict(cfg,rt,root,u):
    import torch
    reader,bridge,rule = dual._freeze(cfg,rt)
    net = dual.load_pgt2(cfg,rt,'cuda:0',aligned_run=dual.E_RUN)
    probe = np.random.default_rng(0).normal(size=(2,2,256)).astype('float32')
    require(np.allclose(dual.restore(net,probe,2)[:1],dual.restore(net,probe[:1],1),
                        atol=.001,rtol=.001),'Cross-packet coupling')
    print('PGT2_SMOKE_PASS',u['rx'],flush=True)
    before = [[v.clone() for v in m.state_dict().values()] for m in (reader,net)]
    parent = root.parent/cfg['reference']
    require(read(parent/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Missing frozen inputs')
    cap = dual.inputs(cfg,rt,parent,u)
    srcdir = prior.leaf(parent,u)
    meta = read(srcdir/'complete.json')
    require(meta['seed']==cfg['seed'] and meta['capsule_id']==u['capsule_id'] and
            not meta['query_fit'] and not meta['truth_read'] and meta['model']==cfg['aligned'],
            'Wrong parent scope')
    dest = prior.leaf(root,u)
    dest.mkdir(exist_ok=False,parents=True)
    states = registration(cfg,rt,root,u,cap,srcdir,dest,rule)
    if cfg['primary']=='prefix_evidence':
        return review_frozen(cfg,rt,root,u,cap,dest,states,reader,bridge,net,before)
    originals = cfg['primary']=='originals'
    if originals or cfg['primary']=='spectral_domain':
        scoredir = root.parent/cfg['original_source' if originals else 'scores_from']
        require(read(scoredir/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
                'Missing source predictions')
        cache = prior.leaf(scoredir,u)
        frozen = read(cache/'complete.json')
        require(frozen['seed']==cfg['seed'] and frozen['capsule_id']==u['capsule_id'] and
                not frozen['query_fit'] and not frozen['truth_read'] and frozen['model']==cfg['aligned'],
                'Wrong score source state')
    start = perf_counter()
    ids = src.query_ids(cap,u,u['splits'][-1])
    x = np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[ids]
    cols = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    features = dual.mapped(reader,bridge,net,cols,x,rt['batch_size'])
    query_s = perf_counter()-start
    print('FEATURES',u['rx'],len(ids),flush=True)
    index = {v:i for i,v in enumerate(ids)}
    scored = cache if originals else srcdir
    arms = (*ALL,*MORE,*SPECTRAL,*REVIEW) if originals else prior.ARMS
    rows = []
    for row,model in states:
        n,sid = row['n'],row['sid']
        q = src.query_ids(cap,u,sid)
        names = model.previous.pair.raw.methods[-1].names
        pos = np.array([index[v] for v in q])
        with np.load(scored/f'pred-{n}.npz',allow_pickle=False) as z:
            require(str(z['sid'])==sid and np.array_equal(z['names'],names) and
                    np.array_equal(z['ids'],q),'Mismatched frozen record')
            arr = {t+k:z[t+k] for t in (('','old_','new_') if n else ('','old_')) for k in arms}
            rho = z['coherence']
            extra = {k:z[k] for k in ('s_prefix_evidence','s_pe_direct','prefix_evidence','pe_direct')} if originals else {}
        start = perf_counter()
        if not originals and isinstance(model,SpectralDomain):
            with np.load(cache/f'pred-{n}.npz',allow_pickle=False) as z:
                require(str(z['sid'])==sid and np.array_equal(z['names'],names) and
                        np.array_equal(z['ids'],q),'Wrong score order')
                extra = {k:z[k] for k in ('s_memory','s_mem_direct','background','bg_direct','guarded','guard_direct')}
        parts = []
        used = 0
        for j in range(0,len(q),256):
            items = pos[j:j+256]
            batch = [{k:v[items] for k,v in side.items()} for side in features]
            prev = {k:v[j:j+256] for k,v in arr.items() if k.endswith(('memory','mem_direct'))}
            prev.update({k:v[j:j+256] for k,v in extra.items()})
            block,count = (replay_originals if originals else replay)(model,*batch,prev,names)
            parts.append(block)
            used += count
        arr.update({k:np.concatenate([part[k] for part in parts]) for k in parts[0]})
        reference = arr['prefix_evidence' if originals else 'memory']
        changed = np.flatnonzero(arr[model.primary]!=reference)
        if originals:
            row['renamed_original'] = int((reference[changed]<6).sum())
            row['restored_original'] = int((reference[changed]>=6).sum())
        if isinstance(model,Background):
            reclaim = (arr['guarded']>=6)&(arr['background']<6)
            require(np.array_equal(arr['background'][~reclaim],arr['bg_no_return'][~reclaim]),
                    'Unmatched rescue ablation')
            row['returned'] = int(((arr['guarded']>=6)&(arr[model.primary]<6)).sum())
        if isinstance(model,SpectralDomain):
            require(np.array_equal(arr['spectral_domain']<6,arr['sd_calibration']<6) and
                    np.array_equal(arr['old_spectral_domain'],arr['old_sd_calibration']),
                    'Order correction changed group')
        row.update(rescored=used,switches=len(changed),count=len(q),decision_s=perf_counter()-start)
        loc = int(changed[0]) if len(changed) else 0
        idx = pos[loc]
        one = [{k:v[idx:idx+1] for k,v in path.items()} for path in features]
        tick = perf_counter()
        result = model.predict_one(*one)
        row['one_s'] = perf_counter()-tick
        for arm,key in [(model.primary,'scores'),(model.direct_key,'direct'),('memory','parent_scores')]:
            v = result[key][None]
            require(_decisions(v,names)[0][0]==arr[arm][loc], 'Single packet replay changed')
            if n:
                require(_decisions(v[:,6:],names[6:])[0][0]+6==arr['new_'+arm][loc],
                        'Single packet newcomer mismatch')
        if originals:
            require(np.allclose(result['paired_match'],arr['paired_match'][loc],atol=1.e-6,rtol=1.e-6),
                    'Single packet product mismatch')
        elif isinstance(model,Background):
            require(np.allclose(result['paired_z'],arr['paired_z'][loc],atol=1.e-6,rtol=1.e-6),
                    'Single packet background mismatch')
        with (dest/f'pred-{n}.npz').open('xb') as f:
            np.savez_compressed(f,names=names,sid=sid,ids=q,coherence=rho,**arr)
        rows.append(row)
        print('PREDICTED',u['pool'],u['rx'],n,len(q),used,len(changed),flush=True)
    for model,frozen in zip((reader,net),before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen front end changed')
    write(dest/'complete.json',dict(rows=rows,query_s=query_s,capsule_id=u['capsule_id'],
          model=cfg['aligned'],seed=cfg['seed'],truth_read=False,query_fit=False,
          peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    parent = root.parent/cfg['reference']
    for u in cfg['units']:
        cap = dual.inputs(cfg,rt,parent,u)
        dest,srcdir = prior.leaf(root,u),prior.leaf(parent,u)
        result = read(dest/'complete.json')
        require(not result['truth_read'] and not result['query_fit'] and result['seed']==cfg['seed']
                and result['model']==cfg['aligned'] and result['capsule_id']==u['capsule_id'],'Wrong run')
        for n,sid,row in zip(cfg['sessions'],u['splits'],result['rows'],strict=True):
            q = src.query_ids(cap,u,sid)
            with np.load(dest/f'pred-{n}.npz',allow_pickle=False) as z, \
                 np.load(srcdir/f'pred-{n}.npz',allow_pickle=False) as orig:
                require(row['sid']==sid==str(z['sid']) and n==row['n'] and np.array_equal(z['ids'],q)
                        and np.array_equal(z['names'],orig['names']) and np.array_equal(orig['ids'],q),
                        'Wrong stage or order')
                for arm in cfg['arms'][len(prior.ARMS):]:
                    if arm in ORIGINALS:
                        check_originals(z,arm,n)
                        continue
                    first = 'mem_direct' if arm in ('guard_direct','bg_direct','sd_direct','pe_direct') else 'memory'
                    base = orig[first]
                    final = z[arm]
                    require(final.shape==q.shape and ((final>=0)&(final<n+6)).all() and
                            np.array_equal(final[base<6],base[base<6]),'Protected decision changed')
                    if arm in EXTRA or arm=='bg_no_return':
                        require(np.array_equal(final<6,base<6) and
                                np.array_equal(z['old_'+arm],orig['old_'+first]),'Group changed')
                    if n:
                        w = z['new_'+arm]
                        require(w.shape==q.shape and ((w>=6)&(w<n+6)).all(),'Wrong new class')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args = p.parse_args()
    cfg,rt,root = context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==cfg['source_data']==dual.LEGACY,'Wrong source episode')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify)
    elif args.op=='predict':
        require(0<=args.index<len(cfg['units']) and args.path=='CONFIRM','Wrong row')
        predict(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root,fresh=True)


if __name__=='__main__':
    main()
