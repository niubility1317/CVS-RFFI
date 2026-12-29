"""R106. Independently score a frozen same-record witness within the enrolled new classes."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import scalr_memory_run as source, scalr_continuity_run as flow, scalr_transfer_run as src
from .io import read, write, require
from .milkr.scalr_corroboration import Corroboration, Guarded
from .milkr.scalr_background import Background
from .milkr.scalr_spectral_domain import SpectralDomain
from .milkr.scalr_prefix_evidence import PrefixEvidence
from .milkr.scalr_originals import Originals
from .scalr_dual import folder,inputs
from .scalr_shared_run import context
from .scalr_paired_handoff import load
from .r42_suite_worker import _decisions


MODULE = 'experiments.pamf_phase2_practical.scalr_corroborate_run'
PARENT = '20261230-phase2-scalr-memory-wisig-s2026092701-r104'
BASE = source.ALL
ALL = (*BASE,'cor_strong','cor_local','cor_blind','cor_cohort','cor_direct','corroborate')


GUARDED = (*ALL,'guard_low','guard_high','guard_free','guard_direct','guarded')


BACKGROUND = (*GUARDED,'bg_direct','bg_initial','bg_release','bg_no_return','bg_local','bg_joint',
              'background','before0','after0','before1','after1')


SPECTRAL = (*BACKGROUND,'sd_direct','sd_initial','sd_calibration','sd_order','sd_guard','sd_uniform',
            'spectral_domain','sd_before0','sd_after0','sd_before1','sd_after1')


HISTORICAL=(*SPECTRAL,'pe_direct','pe_initial','pe_history','pe_no_prior','pe_narrow','pe_wide','prefix_evidence')


ORIGINALS=(*HISTORICAL,'orig_direct','orig_inside','orig_only','orig_wide','orig_single','orig_band','originals')


def variant(cfg):
    if cfg['solver']=='scalr_originals':
        return Originals
    if cfg['solver']=='scalr_prefix_evidence':
        return PrefixEvidence
    if cfg['solver']=='scalr_spectral_domain':
        return SpectralDomain
    if cfg['solver']=='scalr_background':
        return Background
    return Guarded if cfg['solver']=='scalr_guarded' else Corroboration


def check(cfg):
    if variant(cfg) is Originals:
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_prefix_evidence_20261230.json')
        check(prev)
        require(cfg['paths']==['ORIGINALS'] and cfg['arms']==list(ORIGINALS) and cfg['primary']=='originals'
                and all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','arms','primary','paths')),
                'Wrong original-group transfer')
        return
    if variant(cfg) is PrefixEvidence:
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_spectral_domain_20261230.json')
        check(prev)
        require(cfg['paths']==['EVIDENCE'] and cfg['arms']==list(HISTORICAL) and cfg['primary']=='prefix_evidence'
                and all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','arms','primary','paths')),
                'Wrong review conditions')
        return
    if variant(cfg) is SpectralDomain:
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_background_20261230.json')
        check(prev)
        require(cfg['paths']==['SPECTRAL'] and cfg['arms']==list(SPECTRAL) and cfg['primary']=='spectral_domain'
                and all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','arms','primary','paths')),
                'Mismatched spectral prefix')
        return
    if variant(cfg) is Background:
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_guarded_20261230.json')
        check(prev)
        require(cfg['paths']==['BACKGROUND'] and cfg['arms']==list(BACKGROUND) and cfg['primary']=='background' and
                all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','arms','primary','paths')),
                'Mismatched background prefix')
        return
    if variant(cfg) is Guarded:
        prev = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_corroborate_20261230.json')
        check(prev)
        require(cfg['paths']==['GUARDED'] and cfg['arms']==list(GUARDED) and cfg['primary']=='guarded' and
                all(cfg[k]==prev[k] for k in prev if k not in ('run_id','solver','arms','primary','paths')),
                'Mismatched guarded prefix')
        return
    require(cfg['solver']=='scalr_corroborate','Unknown witness method')
    ref = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_memory_20261230.json')
    source.check(ref)
    require(cfg['memory_source']==PARENT==ref['run_id'] and cfg['paths']==['CORROBORATE']
            and cfg['arms']==list(ALL) and cfg['primary']=='corroborate' and
            all(cfg[k]==ref[k] for k in ('parent','parent_commit','seed','source_data','open_source',
                'reference','aligned','shots','alignment','sessions','units','gate','osr','cached',
                'recipe','prior','links','source_pair','prior_weight','calibration')), 'Wrong historical calibration')


def build(cfg,rt,cap,u,dirs,out,rule):
    states,names,seen = [],[],[]
    d0,d1,d2,d3,d4,d5,d6 = dirs
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        start = perf_counter()
        verified = src.enrolled(d0,cap,u,n,sid,seen,names)
        h = verified.raw.methods[-1]
        seen,names = list(h.ids), list(h.names)
        require(names[:6]==rt['old_classes'] and h.fixed==rule, 'Wrong receiver or source')
        prev = load(d0,d1,n=n,split_id=sid,steering_dir=d2,continuity_dir=d3,trust_dir=d4,stack_dir=d5,memory_dir=d6)
        load_s = perf_counter()-start
        start = perf_counter()
        obj = variant(cfg).fit(prev)
        elapsed = perf_counter()-start
        path = out/f'{obj.primary}-{n}.npz'
        obj.save(path)
        obj = variant(cfg).load(path,prev)
        require(prev.cut==({0:0,5:6,10:11,20:16}[n]), 'Incorrect previous roster')
        row = dict(sid=sid,n=n,load_s=load_s,fit_s=elapsed,state_bytes=path.stat().st_size)
        states.append((row,obj))
        print('REGISTERED',u['rx'],n,len(seen),flush=True)
    return states


def reference(dirs,n,sid,names,ids):
    with np.load(dirs[6]/f'pred-{n}.npz',allow_pickle=False) as full:
        require(str(full['sid'])==sid and np.array_equal(full['names'],names)
                and np.array_equal(full['ids'],ids), 'Unmatched predictions')
        arr = {k+a:full[k+a] for k in (('','old_','new_') if n else ('','old_')) for a in BASE}
        evidence = dict(memory=full['s_memory'],mem_direct=full['s_mem_direct'])
        for arm,v in evidence.items():
            require(np.array_equal(_decisions(v,names)[0],arr[arm]), 'Incorrect class table')
    return arr,tuple(evidence.values())


def forward(cfg,rt,root,u):
    import torch
    rule = flow.angle.smoke(cfg,rt)
    cap = inputs(cfg,rt,root.parent/cfg['reference'],u)
    dirs = [folder(root.parent/cfg[k],u) for k in
            ('reference','cached','prior','source_pair','prior_weight','calibration','memory_source')]
    out = folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    for d in dirs:
        meta = read(d/'complete.json')
        require(meta['capsule_id']==u['capsule_id'] and not meta['truth_read'] and
                not meta['query_fit'] and meta['model']==cfg['aligned'], 'Inconsistent parent data')
    states = build(cfg,rt,cap,u,dirs,out,rule)
    start = perf_counter()
    allids = src.query_ids(cap,u,u['splits'][-1])
    lookup = {v:i for i,v in enumerate(allids)}
    features = flow.read_features(dirs[1],cap,u,allids)
    shared = perf_counter()-start
    rows = []
    for row,model in states:
        n,sid = row['n'],row['sid']
        names = model.previous.pair.raw.methods[-1].names
        ids = src.query_ids(cap,u,sid)
        pos = np.asarray([lookup[i] for i in ids])
        start = perf_counter()
        arr,evidence = reference(dirs,n,sid,names,ids)
        chunks = []
        evidence_rows = []
        for j in range(0,len(pos),512):
            idx = pos[j:j+512]
            a,b = [{k:v[idx] for k,v in side.items()} for side in features]
            scores,details = model.evaluate(a,b,*[s[j:j+512] for s in evidence])
            chunks.append(scores)
            evidence_rows.append(details)
        row['count'] = len(ids)
        for key in chunks[0]:
            v = np.concatenate([v[key] for v in chunks])
            arr[key],arr['old_'+key] = _decisions(v,names)
            if n:
                arr['new_'+key] = _decisions(v[:,6:],names[6:])[0]+6
            baseline = 'mem_direct' if key in ('cor_direct','guard_direct','bg_direct','sd_direct','pe_direct') else 'memory'
            if key in ORIGINALS[len(HISTORICAL):]:
                ref = 'pe_direct' if key=='orig_direct' else 'prefix_evidence'
                base = arr[ref]
                require(((arr[key]<6)|(arr[key]==base)).all() and
                        (not n or np.array_equal(arr['new_'+key],arr['new_'+ref])),
                        'Original refinement nominated a different arrival')
                if key=='orig_inside':
                    require(np.array_equal(base<6,arr[key]<6),'Within-only group changed')
            elif key in GUARDED or key=='bg_no_return':
                require(np.array_equal(arr['old_'+key],arr['old_'+baseline]) and
                        np.array_equal(arr[key]<6,arr[baseline]<6),'Witness changed group decision')
            else:
                old = arr[baseline]<6
                require(np.array_equal(arr[key][old],arr[baseline][old]),'Overrode protected original')
            if key in (model.primary,model.direct_key):
                arr['s_'+key] = v
        arr.update({k:np.concatenate([t[k] for t in evidence_rows]) for k in evidence_rows[0]})
        row['decision_s'] = perf_counter()-start
        if model.primary in ('guarded','background') and model.previous.cut>6:
            cut = model.previous.cut
            for base,alternate in [('memory','guarded'),('mem_direct','guard_direct')]:
                protected = (arr[base]>=6)&(arr[base]<cut)
                require((arr[alternate][protected]<cut).all(),'Newest cohort overrides incumbent')
        if isinstance(model,Background):
            reclaim = (arr['guarded']>=6)&(arr['background']<6)
            require(np.array_equal(arr['background'][~reclaim],arr['bg_no_return'][~reclaim]),
                    'Recovery ablation mismatch')
            row['returned'] = int(((arr['guarded']>=6)&(arr[model.primary]<6)).sum())
        if isinstance(model,SpectralDomain):
            require(np.array_equal(arr['spectral_domain']<6,arr['sd_calibration']<6) and
                    np.array_equal(arr['old_spectral_domain'],arr['old_sd_calibration']),
                    'Spectral ranking changed group or original name')
        if isinstance(model,PrefixEvidence):
            for key,base in [('prefix_evidence','spectral_domain'),('pe_direct','sd_direct')]:
                orig = arr[base]<6
                require(np.array_equal(arr[key][orig],arr[base][orig]),'Changed prior original')
            row['review_old']=int((arr['initial_vote']>=0).sum())
            row['review_history']=int((arr['prior_vote']>=0).sum())
        if isinstance(model,Originals):
            before=arr['prefix_evidence']
            row['renamed_original']=int(((before<6)&(before!=arr['originals'])).sum())
            row['restored_original']=int(((before>=6)&(arr['originals']<6)).sum())
        changed = np.flatnonzero(arr[model.primary]!=arr['memory'])
        row['switches'] = len(changed)
        # A fixed replay check on the first changed row when there is one. No label is opened.
        pick = int(changed[0]) if len(changed) else 0
        if isinstance(model,PrefixEvidence):
            reviewed = np.flatnonzero((arr['initial_vote']>=0)|(arr['prior_vote']>=0))
            if len(reviewed):
                pick = int(reviewed[0])
        if isinstance(model,Originals):
            altered=np.flatnonzero(arr['originals']!=arr['prefix_evidence'])
            if len(altered):
                pick=int(altered[0])
        i = pos[pick]
        sample = [{k:v[i:i+1] for k,v in side.items()} for side in features]
        begin = perf_counter()
        single = model.predict_one(*sample)
        row['one_s'] = perf_counter()-begin
        require(np.allclose(single['scores'],arr['s_'+model.primary][pick],rtol=1e-7,atol=1e-7)
                and np.allclose(single['direct'],arr['s_'+model.direct_key][pick],rtol=1e-7,atol=1e-7)
                and np.allclose(single['paired_match'],arr['paired_match'][pick],rtol=1e-7,atol=1e-7),
                'Reconstructed single-packet discrepancy')
        if isinstance(model,SpectralDomain):
            require(np.allclose(single['whitened_z'],arr['whitened_z'][pick],rtol=1.e-6,atol=1.e-6),
                    'Single packet calibration mismatch')
        if isinstance(model,PrefixEvidence):
            require(single['initial_vote']==arr['initial_vote'][pick] and
                    single['prior_vote']==arr['prior_vote'][pick], 'Single packet prefix mismatch')
        if u['scope']=='open':
            flow.add_verifier(cfg,root,n,ids,names,sid,arr,cfg['arms'])
        with (out/f'pred-{n}.npz').open('xb') as dest:
            np.savez(dest,ids=ids,names=names,sid=sid,**arr)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),len(changed),flush=True)
    write(out/'complete.json',dict(rows=rows,query_s=shared,capsule_id=u['capsule_id'],
          model=cfg['aligned'],truth_read=False,query_fit=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args = p.parse_args()
    cfg,rt,root = context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==src.prev.LEGACY,'Source mismatch')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=src.verify)
    elif args.op=='predict':
        require(args.path==cfg['paths'][0] and 0<=args.index<len(cfg['units']),'Wrong dispatch')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
