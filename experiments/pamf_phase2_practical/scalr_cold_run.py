"""C0 predictor. The omitted old supports never enter the fitting API, even at B."""
from time import perf_counter

import numpy as np

from .episodic_experiment import split_rows
from .io import read, write, require
from .milkr.prior_fusion import head_columns
from .milkr.scalr_cold import MODES, Cold, coordinates
from .r42_suite_worker import _decisions, subset
from .scalr_pilot import _freeze
from .scalr_shared_run import bindings, context, mapping, task_dir


def increment(spec, prior_n):
    """Select only newly enrolled target identities. Old supports remain outside both sides."""
    n, k = spec['new_count'], spec['k']
    require(k==5 and prior_n<n and n in (5,10,20) and len(spec['support_indices'])==k*(6+n),
            'C0 support budget')
    return np.asarray(spec['support_indices'][(6+prior_n)*k:],np.int64)


def predict(config,index,path):
    import torch
    from .features import load_G
    cfg,rt,root = context(config)
    require(cfg['solver']=='cold' and path in cfg['paths'] and cfg['shots']==5,'Wrong C0 invocation')
    u = cfg['units'][index]
    out = task_dir(root,path,u)
    out.mkdir(parents=True,exist_ok=False)
    reader,bridge,_ = _freeze(cfg,rt)
    engine = load_G(rt,'cuda:0') if path=='S1Q1' else None
    if engine is not None:
        probe = np.random.default_rng(0).normal(size=(2,2,256)).astype(np.float32)
        test = mapping(reader,bridge,engine,list(range(6)),probe,2)
        require(np.isfinite(coordinates(test)).all(),'Frozen DURA probe')
        print('DURA_SMOKE_PASS',flush=True)
    models = [reader]+([engine.pipeline.model] if engine is not None else [])
    before = [[v.clone() for v in m.state_dict().values()] for m in models]
    cap,capsule = bindings(cfg,rt,u)
    bank = np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)
    ids = np.load(cap/'ids.npy',mmap_mode='r',allow_pickle=False)
    specs,states,records = [],[],[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        spec = read(cap/'splits'/(sid+'.json'))
        names = spec['registered_classes']
        require(spec['split_id']==sid and spec['capsule_id']==capsule and spec['receiver']==u['rx']
                and spec['new_count']==n and spec['k']==5 and len(names)==6+n
                and spec['protocol_schema']=='p2_min_v1' and spec['phase2_data_status']=='VALIDATED_ONCE',
                'Unmatched C0 split')
        if not n:
            columns = head_columns(read(rt['source_contract'])['classes'],names)
            states.append({})
        else:
            previous = specs[-1]
            require(spec['support_indices'][:len(previous['support_indices'])]==previous['support_indices']
                    and names[:len(previous['registered_classes'])]==previous['registered_classes'],
                    'Inconsistent C0 append')
            selected = increment(spec,previous['new_count'])
            # Existing split labels are class-major. No old target labels or IQ are loaded.
            labels = np.repeat(np.arange(6+previous['new_count'],6+n),5)
            target = np.load(cap/'support_labels'/(sid+'.npy'),mmap_mode='r',allow_pickle=False)
            require(np.array_equal(target[(6+previous['new_count'])*5:],labels),'New class order')
            start = perf_counter()
            features = mapping(reader,bridge,engine,columns,bank[selected],5)
            x = coordinates(features)
            feature_s = perf_counter()-start
            heads = {}
            for mode in MODES:
                tic = perf_counter()
                h = Cold.append(names,x,labels,ids[selected],mode,path,cfg['run_id']+'/'+path+'/'+sid,
                                states[-1].get(mode))
                fit_s = perf_counter()-tic
                file = out/f'{mode}-{n}.npz'
                h.save(file)
                heads[mode] = Cold.load(file)
                records.append(dict(mode=mode,n=n,old_target_count=0,new_target_count=5*n,
                                    added=len(selected),fit_s=fit_s,feature_s_shared=feature_s,
                                    bytes=file.stat().st_size,coefficients=h.coef.tolist()))
            states.append(heads)
        specs.append(spec)
        print('C0_REGISTERED',n,0,5*n,flush=True)
    write(out/'fits.json',records)
    # The same withheld old records as the comparison tasks are excluded from query too.
    union = split_rows(cap,specs[-1])
    pos = np.full(len(bank),-1,np.int64)
    pos[union] = np.arange(len(union))
    start = perf_counter()
    all_features = mapping(reader,bridge,engine,columns,bank[union],rt['batch_size'])
    seconds = perf_counter()-start
    print('FEATURES',path,len(union),flush=True)
    start = perf_counter()
    rows = []
    for spec,heads in zip(specs,states,strict=True):
        query = split_rows(cap,spec)
        require((pos[query]>=0).all() and len(query)==spec['query_count'],'Incorrect C0 complement')
        n = spec['new_count']
        collect = {a:[] for a in MODES} if n else {'A0':[]}
        for offset in range(0,len(query),rt['decision_batch']):
            take = pos[query[offset:offset+rt['decision_batch']]]
            f = subset(all_features,take)
            x,p = coordinates(f), f['teacher_probs']
            for arm in collect:
                if n:
                    score = heads[arm].predict(x,p)[0]
                    if offset==0:
                        one = heads[arm].predict_one(subset(f,np.array([0])))
                        require(np.allclose(one['scores'],score[0],atol=1e-8,rtol=0),'C0 single query drift')
                else:
                    score = np.log(p.clip(min=1e-12))
                win,old = _decisions(score,spec['registered_classes'])
                rank = np.argsort(-score,axis=1,kind='stable')[:,:5]
                collect[arm].append(np.column_stack((win,old,rank)).astype(np.int16))
        files = {}
        for arm,blocks in collect.items():
            file = out/f'pred-{arm}-{n}.npz'
            a = np.concatenate(blocks)
            with file.open('xb') as stream:
                np.savez_compressed(stream,query_indices=query,predicted_indices=a[:,0],
                                    old_restricted_indices=a[:,1],top5=a[:,2:])
            files[arm] = str(file)
        if not n:
            files.update({a:files['A0'] for a in MODES})
        rows.append(dict(n=n,split_id=spec['split_id'],files=files))
        print('PREDICTED_C0',path,index,n,len(query),flush=True)
    for model,frozen in zip(models,before):
        require(all(torch.equal(v,t) for v,t in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen model changed')
    write(out/'complete.json',dict(rows=rows,capsule_id=capsule,seed=cfg['seed'],path=path,
          feature_s=seconds,decision_s=perf_counter()-start,old_target_count=0,truth_read=False,
          query_fit=False,peak_bytes=torch.cuda.max_memory_reserved()))
