"""Fit the paired verifier once on matched source views. No use of evaluation queries."""
import os
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime,_freeze
from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features,head_columns
from .train_exposure import data,sample
from .train_contrast import novel_public



def paired_bank(src,role,cfg,rt):
    x,m = data(src,role,cfg,rt,'raw')
    g,o = data(src,role,cfg,rt,'dura')
    require(x.shape==g.shape and set(m)==set(o) and all(np.array_equal(m[k],o[k]) for k in m),
            'Mismatched physical bank')
    return (x,g),m


def run(path,config):
    cfg,rt,root = runtime(config)
    twins = cfg['verifier']=='twins'
    calendar = cfg['verifier']=='calendar'
    if calendar:
        from .calendar import Calendar as Model,ARMS,source_fit,Extract,train as train_calendar
    elif twins:
        from .twins import Twins as Model,ARMS,source_fit,Extract,train as train_twins
    elif cfg['verifier']=='precision':
        from .precision import Precision as Model,ARMS,source_fit,fit_space,Extract
        from .spectral import extract
    elif cfg['verifier']=='axis_transfer':
        from .axis_transfer import AxisTransfer as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='cycle_pair':
        from .cycle_pair import Coherence as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='mirror':
        from .mirror import Mirror as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='replicates':
        from .replicates import Replicates as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='slope':
        from .slope import Slope as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='signature':
        from .signature import Pattern as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='conditional':
        from .conditional import Conditional as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='competition':
        from .competition import Competitive as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='support_transfer':
        from .support_transfer import SupportTransfer as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='crossfield':
        from .crossfield import CrossField as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='ranking':
        from .ranking import Ranked as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='profile':
        from .profile import Profile as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='relative':
        from .relative import Relative as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='tangent':
        from .tangent import Tangent as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='window':
        from .window import Windows as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='spectral':
        from .spectral import Spectral as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='shared_negative':
        from .shared_negative import SharedNegative as Model,ARMS,source_fit,extract
    elif cfg['verifier']=='quality':
        from .quality import Quality as Model,ARMS,source_fit,extract
    else:
        from .fusion import Fusion as Model,ARMS,source_fit,extract
    require(cfg['verifier'] in ('fusion','quality','shared_negative','spectral','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','precision','twins','calendar') and path==('osr' if cfg['verifier'] in ('spectral','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','precision','twins','calendar') else 'dura') and cfg['paths']==['raw','dura'],
            'Unexpected fused run')
    out = root/'source-paired'
    out.mkdir()
    start = perf_counter()
    reader,bridge,_ = _freeze(cfg,rt)
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    src = root.parent/cfg['source_bank']/'cache'
    inputs,l = paired_bank(src,'L',cfg,rt)
    aux,o = paired_bank(src,'OE',cfg,rt)
    ix,jx = sample(l,o,np.random.default_rng(cfg['pair_seed']))
    rx,day,y = (l[k][ix] for k in ('rx_i','day_i','y'))
    require(np.array_equal(rx,o['rx_i'][jx]) and np.array_equal(day,o['day_i'][jx]),'Receiver day mismatch')

    def encoder(iq,restored):
        f,_ = orbit_features(reader,iq,'cuda:0',cfg['batch'],True)
        return bridge.transform(f,restored=restored,old_columns=columns),f

    cycle = cfg['verifier']=='cycle_pair'
    axes = cfg['verifier']=='axis_transfer'
    if cycle or axes:
        from .cycle_pair import cached, cached_prefix
        original = root.parent/cfg['mirror_ref']
        base = read(original/'source-paired/frozen.json')
        require(base['model']=='mirror' and base['seed']==cfg['pair_seed'] and
                base['source']==cfg['source_bank'] and base['parent']==cfg['parent'] and
                base['query_reads']==base['target_reads']==base['OE_rows']==0 and
                not base['OE_TX_read'] and base['holdout_rx_index']==8, 'Mismatched source features')

    def descriptors(bank,idx,role=None,ids=None):
        if axes:
            return cached_prefix(original/'source-input',role,idx if ids is None else ids)
        if cycle:
            return cached(original/'source-input',role,idx if ids is None else ids,
                          bank[0][idx],bank[1][idx])
        return extract(bank[0][idx],bank[1][idx],encoder)

    train = rx!=8
    run_info = {}
    if calendar:
        run_info = train_calendar([v[ix[train]] for v in inputs],rx[train],day[train],y[train],
                                  cfg['twin_seed'],cfg['twin_epochs'],out)
        extract = Extract(out)
    elif twins:
        known_train = [v[ix[train]] for v in inputs]
        anonymous_train = [v[jx[train]] for v in aux]
        run_info = train_twins(known_train,anonymous_train,rx[train],day[train],
                               cfg['twin_seed'],cfg['twin_epochs'],out)
        extract = Extract(out)
    feature = descriptors(inputs,ix[train],'fit')
    if cfg['verifier']=='precision':
        feature,run_info = fit_space(feature,rx[train],day[train],y[train],out)
        extract = Extract(out)
    save_front = cfg['verifier']=='mirror'
    if save_front:
        from .mirror import save_frontend
        save_frontend(root, 'fit', feature, ix[train])
    t = perf_counter()
    frozen = {}
    if cfg['verifier'] in ('quality','shared_negative','spectral','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','precision','twins','calendar'):
        source = 'spectral' if cfg['verifier'] in ('window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','precision','twins','calendar') else 'fusion'
        if cfg['verifier'] in ('profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer'):
            source = 'relative'
        prior = root.parent/cfg[source+'_ref']/'source-paired'
        base = read(prior/'frozen.json')
        require(base['model']==source and base['path']=='paired' and base['parent']==cfg['parent']
                and base['seed']==cfg['pair_seed'] and base['source']==cfg['source_bank']
                and base['query_reads']==base['target_reads']==base['OE_rows']==0 and not base['OE_TX_read']
                and base['holdout_rx_index']==8 and base['fit_probes']==6912,'Wrong paired source')
        with np.load(prior/'basis.npz',allow_pickle=False) as a:
            frozen = dict(table=a['table'])
    if cfg['verifier']=='shared_negative':
        frozen['auxiliary'] = descriptors(aux,jx[train])
    params,diag = source_fit(feature,rx[train],day[train],y[train],**frozen)
    require(np.isfinite(params['table']).all(),'Invalid fused coefficients')
    with (out/'basis.npz').open('xb') as file:
        np.savez(file,**params)
    write(out/'frozen.json',dict(path='paired',model=cfg['verifier'],seed=cfg['pair_seed'],source=cfg['source_bank'],
          L_s_rows=int(train.sum()),OE_rows=int(train.sum()) if twins or 'auxiliary' in frozen else 0,OE_TX_read=False,holdout_rx_index=8,
          parent=cfg['parent'],target_reads=0,query_reads=0,fit_probes=6912,fits=diag,encoder_training=run_info,
          solve_seconds=perf_counter()-t,train_seconds=perf_counter()-start,
          source_gpu_mib=torch.cuda.max_memory_reserved()/2**20))
    print('FROZEN_SHARED',int(train.sum()),flush=True)
    supp = np.concatenate([np.flatnonzero((rx==8)&(day==1)&(y==i))[:5] for i in range(6)])
    check = np.flatnonzero((rx==8)&(day!=1))
    require(len(supp)==30 and not np.intersect1d(supp,check).size and len(check)==288,'Wrong source split')
    support_features = descriptors(inputs,ix[supp],'support')
    if save_front:
        save_frontend(root, 'support', support_features, ix[supp])
    if axes:
        from .axis_transfer import NATIVE
        with (out/'support-native.npz').open('xb') as stream:
            np.savez(stream, z=support_features[:,NATIVE])
    state = Model.register(support_features.reshape(6,5,feature.shape[1],320),params=params)

    def predict(tag,f,ids):
        if save_front:
            save_frontend(root, tag, f, ids)
        s = np.concatenate([state.scores(f[i:i+128])[0] for i in range(0,len(f),128)])
        require(s.shape==(len(set(ids)),len(ARMS)) and np.isfinite(s).all(),'Invalid held predictions')
        if axes and tag in ('known','novel'):
            with (out/(tag+'-native.npz')).open('xb') as stream:
                np.savez(stream,ids=ids,z=f[:,NATIVE])
        if cycle and tag in ('known','novel'):
            with (out/(tag+'-cycles.npz')).open('xb') as stream:
                np.savez(stream, ids=ids, z=f[:, -2:, :62])
        if cfg['verifier']=='mirror' and tag in ('known','novel'):
            with (out/(tag+'-mirror.npz')).open('xb') as stream:
                np.savez(stream, ids=ids, z=f[:, -2:, :18])
        if calendar and tag in ('known','novel'):
            with (out/(tag+'-embeddings.npz')).open('xb') as file:
                np.savez(file,ids=ids,z=f[:,55:,:48])
        with (out/(tag+'.npz')).open('xb') as file:
            np.savez(file,ids=ids,scores=s,arms=ARMS)
    known_ids = np.load(src/'L/ids.npy')[ix[check]]
    aux_ids = np.load(src/'OE/ids.npy')[jx[check]]
    predict('known',descriptors(inputs,ix[check],'known',known_ids),known_ids)
    predict('auxiliary',descriptors(aux,jx[check],'auxiliary',aux_ids),aux_ids)
    raw,ids = novel_public(src,rt,cfg,'raw')
    restored,other = novel_public(src,rt,cfg,'dura')
    require(np.array_equal(ids,other),'Novel paths differ')
    if axes:
        final = cached_prefix(original/'source-input','novel',ids)
    else:
        final = cached(original/'source-input','novel',ids,raw,restored) if cycle else extract(raw,restored,encoder)
    predict('novel',final,ids)
    write(out/'blind.json',dict(path='paired',counts=[288,288,420],truth_read=False,arms=list(ARMS)))
    print('HELD_PREDICTED paired 288 288 420',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
    worker = 'separate_predict' if sys.argv[1]=='osr' else 'gallery_predict'
    os.execv(sys.executable,[sys.executable,'-u','-m','experiments.osr.'+worker,*sys.argv[1:]])
