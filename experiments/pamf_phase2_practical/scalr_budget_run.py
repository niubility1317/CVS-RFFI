"""P2 raw K/N panel. One physical worker per receiver and budget, no cross-budget state."""
from pathlib import Path
from time import perf_counter

import numpy as np

from .episodic_experiment import split_rows
from .episodic_io import load_task
from .io import read, write, require
from .milkr.prior_fusion import head_columns
from .milkr.scalr_budget import Budget, SESSIONS, subset
from .r42_suite_worker import array_bytes, _decisions
from .scalr_pilot import _freeze
from .scalr_shared_run import bindings, context, mapping, matched, task_dir


def check(cfg):
    units = cfg['units']
    method = cfg.get('readout','spectral')
    if cfg['seed']==2026092701:
        pools,episode,receivers = ('P01',),'MIX03',('1-1','14-7')
        control = '20261227-phase2-scalr-neighbor-mix03-s2026092701-r88' if method=='neighbor' else '20261226-phase2-scalr-spectral-mix03-s2026092701-r43'
    else:
        require(cfg['seed']==2026092702 and method=='neighbor','Wrong budget seed')
        pools,episode,receivers = ('P02','P03'),'MIX02',('2-1','20-1','7-14','7-7','8-8')
        control = '20261227-phase2-scalr-neighbor-mix02-s2026092702-r89'
    expected = {(p,episode,rx,k) for p in pools for rx in receivers for k in (1,5,10,20)}
    require(cfg['solver']=='budget' and cfg['paths']==['S0Q0'] and cfg.get('restoration') is False
            and method in ('spectral','neighbor') and cfg['published']==control
            and tuple(cfg['sessions'])==SESSIONS and len(units)==len(expected)
            and {(u['pool'],u['episode'],u['rx'],u['k']) for u in units}==expected
            and all(len(u['splits'])==len(set(u['splits']))==len(SESSIONS) for u in units),
            'Wrong raw budget matrix')


def folder(root,u):
    return task_dir(root,'S0Q0',u)/f"K{u['k']}"


def groups_for_order(k,previous,current):
    """This helper is used only after all 20 arrivals have registered."""
    classes = np.arange(25,5,-1)[previous:current]
    return classes,(classes[:,None]*k+np.arange(k)).reshape(-1)


def arms(k,n):
    keys = {'R42','forward'}
    if n==20:
        keys.add('reverse')
        if k==5:
            keys.add('published')
    return keys


def control(cfg,rt,u,spec,capsule):
    source = task_dir(Path(rt['project'])/'runs'/cfg['published'],'S0Q0',u)
    done = read(source/'complete.json')
    require(done['seed']==cfg['seed'] and done['path']=='S0Q0' and done['capsule_id']==capsule
            and done['truth_read'] is False and done['query_fit'] is False,'Unmatched K5 control')
    row, = [r for r in done['rows'] if r['split_id']==spec['split_id'] and r['n']==spec['new_count']]
    return row['files'][cfg.get('readout','spectral')]


def predict(config,index,path):
    import torch
    cfg,rt,root = context(config)
    check(cfg)
    require(path=='S0Q0','Raw only')
    u = cfg['units'][index]
    k = u['k']
    out = folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    for key in ('forward','reverse'):
        (out/key).mkdir()
    reader,bridge,fixed = _freeze(cfg,rt)
    frozen = [a.clone() for a in reader.state_dict().values()]
    cap,capsule = bindings(cfg,rt,u)
    ref = root.parent/u['r42']/'predictions'/u['rx']
    classes = read(rt['source_contract'])['classes']
    states,rows,specs,fits,parts = [],[],[],[],[]
    cumulative = {'forward':0,'reverse':0}

    def register(prev,new_names,f,y,ids,sid,n,order,seconds):
        start = perf_counter()
        state = Budget.extend(prev,k,new_names,f,y,ids,fixed,cfg['run_id']+'/'+order+'/'+sid+'/'+str(n),
                              readout=cfg.get('readout','spectral'))
        fit_s = perf_counter()-start
        size = state.save_delta(out/order,f,y,ids)
        cumulative[order] += size
        if not n:
            cumulative['reverse'] = size
        fits.append(dict(order=order,n=n,registered=len(state.names)*k,new_support=len(y),
                         feature_s=seconds,fit_s=fit_s,delta_bytes=size,checkpoint_bytes=cumulative[order],
                         array_bytes=array_bytes(state)))
        print('REGISTERED',index,order,k,n,len(state.names)*k,flush=True)
        return state

    cut = 0
    for n,sid in zip(SESSIONS,u['splits'],strict=True):
        task = load_task(cap,sid,stage='C' if n else 'B')
        spec = task['split']
        names = spec['registered_classes']
        require(spec['k']==k and spec['new_count']==n and spec['receiver']==u['rx']
                and (not n or (spec['support_indices'][:cut]==specs[-1]['support_indices']
                               and names[:cut//k]==specs[-1]['registered_classes'])),'Changed budget/prefix')
        if not n:
            columns = head_columns(classes,names)
        tic = perf_counter()
        f = mapping(reader,bridge,None,columns,task['support_x'][cut:],k,include_wave=True)
        elapsed = perf_counter()-tic
        parts.append(f)
        state = register(states[-1] if states else None,names[cut//k:],f,task['support_y'][cut:],
                         task['support_ids'][cut:],sid,n,'forward',elapsed)
        states.append(state)
        cut = (6+n)*k
        files = {'R42':matched(ref,capsule,spec,'R42',path,'C' if n else 'B',cfg['seed'])}
        if k==5 and n in (0,20):
            files['forward' if not n else 'published'] = control(cfg,rt,u,spec,capsule)
        rows.append(dict(n=n,split_id=sid,files=files))
        specs.append(spec)

    # Replay in reverse within the fully authorized terminal support. No reverse intermediate queries.
    all_features = {a:np.concatenate([b[a] for b in parts]) for a in parts[0]}
    rev = states[0]
    for lo,n in zip(SESSIONS,SESSIONS[1:]):
        ids,take = groups_for_order(k,lo,n)
        rev = register(rev,[names[i] for i in ids],subset(all_features,take),
                       np.repeat(np.arange(6+lo,6+n),k),task['support_ids'][take],sid,n,'reverse',0.)
    require(set(rev.names)==set(names),'Reversed class table')
    back = [rev.names.index(a) for a in names]
    sample = subset(all_features,np.array([0]))
    tic = perf_counter()
    loaded = Budget.load(out/'forward')
    reload_s = perf_counter()-tic
    require(np.allclose(loaded.predict_one(sample)['scores'],states[-1].predict_one(sample)['scores'],
                        atol=1e-8,rtol=0),'Replay drift')
    timings = []
    for _ in range(12):
        torch.cuda.synchronize()
        tic = perf_counter()
        loaded.predict_received(task['support_x'][0],reader=reader,bridge=bridge,source_classes=classes)
        torch.cuda.synchronize()
        timings.append((perf_counter()-tic)*1000)
    write(out/'fits.json',fits)
    union = split_rows(cap,specs[-1])
    positions = np.full(task['manifest']['received_count'],-1,np.int64)
    positions[union] = np.arange(len(union))
    tic = perf_counter()
    features = mapping(reader,bridge,None,columns,task['query_x'],rt['batch_size'],include_wave=True)
    feature_s = perf_counter()-tic
    print('FEATURES',index,k,len(union),flush=True)
    for state,spec,row in zip(states,specs,rows,strict=True):
        n = row['n']
        q = split_rows(cap,spec)
        require((positions[q]>=0).all() and len(q)==spec['query_count'],'Bad query complement')
        row['seconds'] = {}
        for arm in sorted(arms(k,n)-set(row['files'])):
            model = rev if arm=='reverse' else state
            code = back if arm=='reverse' else list(range(6+n))
            blocks = []
            tic = perf_counter()
            for begin in range(0,len(q),rt['decision_batch']):
                batch = subset(features,positions[q[begin:begin+rt['decision_batch']]])
                value = model.evaluate(batch)[:,code]
                if not begin:
                    one = model.predict_one(subset(batch,np.array([0])))
                    require(np.allclose(one['scores'][code],value[0],atol=1e-8,rtol=0),'Single/batch mismatch')
                pred,old = _decisions(value,spec['registered_classes'])
                top = np.argsort(-value,axis=1,kind='stable')[:,:5]
                blocks.append(np.column_stack((pred,old,top)).astype(np.int16))
            row['seconds'][arm] = perf_counter()-tic
            values = np.concatenate(blocks)
            file = out/f'pred-{arm}-{n}.npz'
            with file.open('xb') as stream:
                np.savez_compressed(stream,query_indices=q,predicted_indices=values[:,0],
                                    old_restricted_indices=values[:,1],top5=values[:,2:])
            row['files'][arm] = str(file)
            print('PREDICTED_BUDGET',index,n,k,arm,len(q),flush=True)
    require(all(torch.equal(a,b) for a,b in zip(reader.state_dict().values(),frozen,strict=True)),'PAMF mutated')
    write(out/'complete.json',dict(rows=rows,capsule_id=capsule,seed=cfg['seed'],path=path,k=k,
        truth_read=False,query_fit=False,peak_bytes=torch.cuda.max_memory_reserved(),reload_s=reload_s,
        feature_s=feature_s,median_ms=float(np.median(timings[2:])),p95_ms=float(np.percentile(timings[2:],95))))


def verify(cfg,rt,root):
    check(cfg)
    for u in cfg['units']:
        cap,capsule = bindings(cfg,rt,u)
        done = read(folder(root,u)/'complete.json')
        require(done['capsule_id']==capsule and done['seed']==cfg['seed'] and done['path']=='S0Q0'
                and done['k']==u['k'] and done['truth_read'] is False and done['query_fit'] is False,'Bad worker')
        for n,row,sid in zip(SESSIONS,done['rows'],u['splits'],strict=True):
            require(row['split_id']==sid and row['n']==n and set(row['files'])==arms(u['k'],n),'Missing arm')
            spec = read(cap/'splits'/(sid+'.json'))
            q = split_rows(cap,spec)
            for filename in row['files'].values():
                with np.load(filename,allow_pickle=False) as a:
                    require(np.array_equal(a['query_indices'],q) and len(q)==spec['query_count']
                            and a['predicted_indices'].shape==q.shape
                            and (not n or a['old_restricted_indices'].shape==q.shape),'Unmatched query')
