"""R98: frozen R97 support banks, one aligned observation, blind candidate tables."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import scalr_dual as prev
from .episodic_experiment import split_rows
from .io import read, write, require
from .milkr.adaptive_residual import fit as fit_r42
from .milkr.prior_fusion import head_columns
from .milkr.scalr_paired_metric import ARMS, Transfer, labels
from .r42_suite_worker import _decisions
from .scalr_shared_run import context

MODULE = 'experiments.pamf_phase2_practical.scalr_transfer_run'
REFERENCE = '20261228-phase2-scalr-r88-pagr-dual-wisig-s2026092701-r97'
OSR = '20261230-phase2-osr-aligned-wisig-s2026092701-r182'
ALL = ('R42','R13',*ARMS)


def check(cfg):
    original = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_dual_20261228.json')
    prev.check(original)
    require(cfg['reference']==original['run_id']==REFERENCE and cfg['osr']==OSR
            and cfg['paths']==['TRANSFER'] and cfg['units']==original['units'][3:]
            and all(cfg[k]==original[k] for k in ('parent','parent_commit','seed','open_source',
                'source_data','aligned','recipe','shots','sessions','alignment')),
            'Wrong transfer matrix, windows or source')
    require(cfg['arms']==list(ALL) and cfg['gate']=='locked_clipped','Unregistered variants')


def enrolled(d,cap,u,n,sid,seen,seen_names):
    base = prev.Dual.load(d,n)
    names, ids, y = labels(base)
    for state,path in [(base.raw,'S0Q0'),(base.restored,'PGT2_F')]:
        h = state.methods[-1]
        require(h.path==path and h.version=='aligned/'+path+'/'+sid,'Wrong parent view or split')
    if u['scope']=='closed':
        s = read(cap/'splits'/(sid+'.json'))
        require(s['k']==5 and s['new_count']==n and s['split_id']==sid
                and s['capsule_id']==u['capsule_id'] and s['phase2_data_status']=='VALIDATED_ONCE'
                and s['protocol_schema']=='p2_min_v1','Changed split')
        sequence = s['registered_classes']
        actual = np.load(cap/'ids.npy',allow_pickle=False)[s['support_indices']]
    else:
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as f:
            require(str(f['capsule_id'])==u['capsule_id'] and str(f['split_id'])==sid
                    and np.array_equal(f['y'],y[len(seen):]),'Wrong enrollment')
            actual = seen+f['ids'].tolist()
            sequence = seen_names+f['names'].tolist()
    require(np.array_equal(ids,actual) and list(names)==sequence and len(names)==6+n
            and ids[:len(seen)].tolist()==seen and list(names[:len(seen_names)])==seen_names,
            'Wrong class order or physical records')
    return base


def query_ids(cap,u,sid):
    if u['scope']=='open':
        with np.load(cap/'query.npz',allow_pickle=False) as f:
            require(set(f)=={'ids','iq'},'Unexpected query data')
            return f['ids']
    return split_rows(cap,read(cap/'splits'/(sid+'.json')))


def bind_osr(choice, ids, names, sid, preds, key, *, arms=ALL):
    # Bind the same frozen verifier only after all SCALR decisions for this stage.
    require(str(choice['space'])=='aligned-prepared-v1' and str(choice['split'])==sid
            and np.array_equal(choice['ids'],ids) and np.array_equal(choice['names'],names)
            and len(set(ids))==len(ids) and list(choice['arms']).count(key)==1,
            'Unpaired verification table')
    table = choice['scores'][:,:,list(choice['arms']).index(key)]
    require(table.shape==(len(ids),len(names)) and np.isfinite(table).all(),'OSR score mismatch')
    return {'gate_'+a:table[np.arange(len(ids)),preds[a]] for a in arms}


def refit(cfg,rt,root,u,cap,source,out,rule):
    seen,names,states = [],[],[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        start = perf_counter()
        parent = enrolled(source,cap,u,n,sid,seen,names)
        h = parent.raw.methods[-1]
        names,seen = list(h.names),list(h.ids)
        require(names[:6]==rt['old_classes'] and h.fixed==rule,'Wrong native source')
        loading = perf_counter()-start
        tick = perf_counter()
        state = Transfer.fit(parent)
        fit = perf_counter()-tick
        state.save(out/f'metric-{n}.npz')
        tick = perf_counter()
        reference = fit_r42(h.features,h.y,np.asarray(h.ids),fixed=rule)
        row = dict(sid=sid,n=n,count=len(seen),load_s=loading,fit_s=fit,r42_s=perf_counter()-tick,
                   state_bytes=(out/f'metric-{n}.npz').stat().st_size)
        states.append((row,state,reference))
        print('REGISTERED',u['rx'],n,len(seen),flush=True)
    return states


def feature_bank(cfg,rt,cap,u,out,reader,bridge,net,seen):
    start = perf_counter()
    if u['scope']=='open':
        with np.load(cap/'query.npz',allow_pickle=False) as f:
            require(set(f)=={'ids','iq'},'Unexpected query field')
            ids,x = f['ids'],f['iq']
        require(not set(ids).intersection(seen) and len(ids)==1728,'Open query mismatch')
    else:
        task = prev.load_task(cap,u['splits'][-1],stage='C')
        ids = split_rows(cap,task['split'])
        x = task['query_x']
        require(not set(task['query_ids']).intersection(seen),'Overlapping supports')
    require(len(set(ids))==len(ids) and x.shape==(len(ids),2,256),'Wrong single observation')
    cols = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    features = prev.mapped(reader,bridge,net,cols,x,rt['batch_size'])
    # Reusable inference-only bank. Every later fit is isolated from this file.
    with (out/'query_views.npz').open('xb') as dest:
        np.savez(dest,ids=ids,capsule_id=u['capsule_id'],**{key+'_'+k:v for key,view in
                 zip(('raw','rec'),features,strict=True) for k,v in view.items() if k!='observed_iq'})
    print('FEATURES',u['rx'],len(ids),flush=True)
    return ids,features,perf_counter()-start


def infer(state,reference,raw,rec):
    out,dist = state.predict(raw,rec)
    f = {k:v for k,v in raw.items() if k!='observed_iq'}
    h = state.base.raw.methods[-1]
    out['R42'] = reference.evaluate(f)[0]
    out['R13'] = h.anchor.evaluate(f,f['z_id'],f['teacher_probs'])['parallel' if len(h.names)>6 else 'B_R']
    return out,dist

def predict(cfg,rt,root,u):
    import torch
    reader,bridge,rule = prev._freeze(cfg,rt)
    net = prev.load_pgt2(cfg,rt,'cuda:0',aligned_run=prev.E_RUN)
    probe = np.random.default_rng(0).normal(size=(2,2,256)).astype('float32')
    require(np.allclose(prev.restore(net,probe,2)[:1],prev.restore(net,probe[:1],1),
                        atol=.001,rtol=.001),'Wrong recovery path')
    print('PGT2_SMOKE_PASS',u['rx'],flush=True)
    before = [[v.clone() for v in m.state_dict().values()] for m in (reader,net)]
    parent = root.parent/cfg['reference']
    cap = prev.inputs(cfg,rt,parent,u)
    source = prev.folder(parent,u)
    out = prev.folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    states = refit(cfg,rt,root,u,cap,source,out,rule)
    allids,features,query_s = feature_bank(cfg,rt,cap,u,out,reader,bridge,net,
                                          states[-1][1].base.raw.methods[-1].ids)
    index = {k:j for j,k in enumerate(allids)}
    rows = []
    for row,state,reference in states:
        n,sid = row['n'],row['sid']
        names = state.base.raw.methods[-1].names
        ids = query_ids(cap,u,sid)
        pos = np.asarray([index[i] for i in ids],int)
        chunks = []
        t0 = perf_counter()
        for j in range(0,len(ids),rt['decision_batch']):
            idx = pos[j:j+rt['decision_batch']]
            batch = [{k:v[idx] for k,v in f.items()} for f in features]
            scores,d = infer(state,reference,*batch)
            if j==0:
                one = [{k:v[:1] for k,v in f.items()} for f in batch]
                model = Transfer.load(out/f'metric-{n}.npz',state.base)
                start = perf_counter()
                single = model.predict_one(*one)
                row['one_s'] = perf_counter()-start
                require(np.allclose(single['scores'],scores['transfer'][0],atol=1.e-7,rtol=1.e-8)
                        and np.allclose(single['distances'],d[0],atol=1.e-7,rtol=1.e-8),
                        'Batch-dependent or mismatched state')
            part = {'distance':d}
            for key in ALL:
                s = scores[key]
                part[key],part['old_'+key] = _decisions(s,names)
                if n:
                    part['new_'+key] = _decisions(s[:,6:],names[6:])[0]+6
                if key in ('raw','pagr','transfer','direct','dual'):
                    part['s_'+key] = s
            chunks.append(part)
        arr = {k:np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
        row['decision_s'] = perf_counter()-t0
        if u['scope']=='open':
            with np.load(root.parent/OSR/'osr'/f'choices-{n+6}.npz',allow_pickle=False) as choice:
                arr.update(bind_osr(choice,ids,names,sid,arr,cfg['gate']))
        with (out/f'pred-{n}.npz').open('xb') as fh:
            np.savez(fh,ids=ids,names=names,sid=sid,**arr)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),flush=True)
    for model,frozen in zip((reader,net),before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen parameters changed')
    write(out/'complete.json',dict(rows=rows,query_s=query_s,capsule_id=u['capsule_id'],
          model=cfg['aligned'],truth_read=False,query_fit=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    for u in cfg['units']:
        cap = prev.inputs(cfg,rt,root.parent/cfg['reference'],u)
        out = prev.folder(root,u)
        d = read(out/'complete.json')
        require(not d['query_fit'] and not d['truth_read'] and d['capsule_id']==u['capsule_id']
                and d['model']==cfg['aligned'],'Unconfirmed row')
        for n,sid,row in zip(cfg['sessions'],u['splits'],d['rows'],strict=True):
            ids = query_ids(cap,u,sid)
            with np.load(out/f'pred-{n}.npz',allow_pickle=False) as z:
                require(str(z['sid'])==sid==row['sid'] and np.array_equal(z['ids'],ids)
                        and len(z['names'])==6+n,'Unpaired output')
                for arm in cfg['arms']:
                    require(z[arm].shape==ids.shape and ((z[arm]>=0)&(z[arm]<6+n)).all()
                            and (z['old_'+arm]<6).all(),'Missing prediction')
                    if n:
                        require(((z['new_'+arm]>=6)&(z['new_'+arm]<6+n)).all(),'Missing arrival rank')
                    if u['scope']=='open':
                        require(np.isfinite(z['gate_'+arm]).all(),'Missing verification')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','predict','score'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--index',type=int)
    parser.add_argument('--path')
    args = parser.parse_args()
    cfg,rt,root = context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==prev.LEGACY,'Wrong source observations')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify)
    elif args.op=='score':
        from .scalr_transfer_score import score
        score(cfg,rt,root)
    else:
        require(args.path=='TRANSFER' and 0<=args.index<len(cfg['units']),'Invalid index')
        predict(cfg,rt,root,cfg['units'][args.index])


if __name__=='__main__':
    main()
