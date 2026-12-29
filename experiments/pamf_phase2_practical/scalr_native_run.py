"""R125. Test a registered native C8 correction against the frozen same-record R117 columns."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import scalr_corroborate_run as previous,scalr_transfer_run as pilot
from . import scalr_continuity_run as flow
from .io import read,write,require
from .milkr.scalr_native_refresh import Registration,native,BASE,ARMS
from .r42_suite_worker import _decisions,orbit_features
from .scalr_dual import folder,inputs,load_pgt2,restore
from .scalr_pilot import _freeze
from .scalr_shared_run import context


MODULE='experiments.pamf_phase2_practical.scalr_native_run'


def check(cfg):
    prior=read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_originals_20261230.json')
    previous.check(prior)
    require(cfg['run_id']!=prior['run_id'] and
            cfg==dict(prior,run_id=cfg['run_id'],solver='scalr_native_refresh',paths=['NATIVE'],
                      source=prior['run_id'],arms=list(ARMS),primary='native_refresh',expected_peak_mib=[1800]),
            'Wrong calibrated reference, support, or nomination policy')


def describe(reader,net,iq,batch=64):
    restored=restore(net,iq,batch)
    return tuple(native(orbit_features(reader,x,'cuda:0',batch,True)[0]) for x in (iq,restored))


def predict_received(registered,reference,iq,*,reader,net,bridge,columns):
    """One raw packet, one restoration and two PAMF orbits for all R117 and R125 scores."""
    from .scalr_paired_handoff import candidates
    if iq.shape!=(2,256) or iq.dtype!=np.float32 or not np.isfinite(iq).all():
        raise ValueError('Expected one aligned received packet')
    head=reference.registration.previous.pair.raw.methods[-1]
    require(tuple(head.names)==registered.names and tuple(head.ids)==registered.ids
            and head.version=='aligned/S0Q0/'+registered.split,'Mismatched R117 registration')
    pair=[]
    full=[]
    for x in (iq[None],restore(net,iq[None],1)):
        feature=orbit_features(reader,x,'cuda:0',1,True)[0]
        full.append(native(feature))
        mapped=bridge.transform(feature,restored=False,old_columns=columns)
        pair.append(dict(mapped,observed_iq=iq[None]))
    existing=candidates(reference,*pair)
    return registered.predict_one(iq,tuple(full),existing),existing


def support(cap,u,sid,n):
    """Open only the indexed registered rows. Never use the complement during enrollment."""
    if u['scope']=='open':
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as f:
            require(set(f)=={'ids','iq','y','names','split_id','capsule_id'} and
                    str(f['capsule_id'])==u['capsule_id'] and str(f['split_id'])==sid,'Bad open split')
            return tuple(f['names']),f['ids'],f['iq'],f['y']
    split=read(cap/'splits'/(sid+'.json'))
    require(split['protocol_schema']=='p2_min_v1' and split['phase2_data_status']=='VALIDATED_ONCE'
            and split['split_id']==sid and split['capsule_id']==u['capsule_id']
            and split['new_count']==n and split['k']==5,'Wrong closed split')
    index=np.asarray(split['support_indices'],dtype=np.int64)
    ids=np.load(cap/'ids.npy',mmap_mode='r',allow_pickle=False)
    require(len(set(index))==len(index)==(6+n)*5 and index.min()>=0 and index.max()<len(ids),
            'Wrong support positions')
    x=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[index]
    y=np.load(cap/'support_labels'/(sid+'.npy'),allow_pickle=False)
    require(np.array_equal(y,np.repeat(np.arange(6+n),5)),'Incorrect class order')
    return tuple(split['registered_classes']),ids[index],x,y


def register(reader,net,cap,original,u,sessions,out):
    states=[]
    state=None
    for n,sid in zip(sessions,u['splits'],strict=True):
        names,ids,iq,y=support(cap,u,sid,n)
        first=0 if state is None else len(state.names)
        if u['scope']=='closed':
            if state is not None:
                require(tuple(ids[:5*first])==state.ids and names[:first]==state.names,
                        'Changed support prefix')
            names,ids,iq,y=names[first:],ids[5*first:],iq[5*first:],y[5*first:]
        start=perf_counter()
        views=describe(reader,net,iq,5)
        elapsed=perf_counter()-start
        start=perf_counter()
        state=Registration.extend(state,names,ids,y,sid,iq,views)
        fit=perf_counter()-start
        with np.load(original/'raw'/f'local-{n}.npz',allow_pickle=False) as h:
            require(tuple(h['ids'])==state.ids and tuple(h['names'])==state.names
                    and str(h['version'])=='aligned/S0Q0/'+sid,'Different enrolled support')
        path=out/f'native-{n}.npz'
        state.save(path)
        reloaded=Registration.load(path,state.names,state.ids,sid)
        row=dict(n=n,sid=sid,registered=len(state.ids),feature_s=elapsed,fit_s=fit,
                 state_bytes=path.stat().st_size)
        states.append((reloaded,row))
        print('REGISTERED',u['rx'],n,len(state.ids),flush=True)
    return states


def observations(cap,u,ids,model):
    if u['scope']=='open':
        with np.load(cap/'query.npz',allow_pickle=False) as z:
            require(set(z)=={'ids','iq'} and np.array_equal(z['ids'],ids),'Wrong open IQ')
            x=z['iq']
        keys=ids
    else:
        keys=np.load(cap/'ids.npy',allow_pickle=False,mmap_mode='r')[ids]
        x=np.load(cap/'received.npy',allow_pickle=False,mmap_mode='r')[ids]
    require(len(set(keys))==len(keys) and set(keys).isdisjoint(model.ids) and
            x.shape==(len(keys),2,256) and x.dtype==np.float32,'Repeated or conflicting support/query')
    return x


def sources(dirs,n,sid,names,ids):
    values=[]
    for index,(path,arms) in enumerate(zip(dirs,(('originals','orig_direct'),('raw','pagr')),strict=True)):
        with np.load(path/f'pred-{n}.npz',allow_pickle=False) as z:
            require(str(z['sid'])==sid and tuple(z['names'])==names and np.array_equal(z['ids'],ids),
                    'Different prediction order')
            if not index:
                arr={prefix+k:z[prefix+k] for k in BASE for prefix in (('','old_','new_') if n else ('','old_'))}
            for k in arms:
                value=z['s_'+k]
                require(np.array_equal(_decisions(value,names)[0],arr[k]),'Inconsistent baseline')
                values.append(value)
    return arr,tuple(values)


def evaluate(state,row,ids,iq,views,pos,arr,baseline):
    names=state.names
    n=len(names)-6
    start=perf_counter()
    values=[]
    for j in range(0,len(pos),256):
        ix=pos[j:j+256]
        desc=tuple(tuple(x[ix] for x in side) for side in views)
        scores=state.evaluate(iq[ix],desc,*(v[j:j+len(ix)] for v in baseline))
        if not j:
            sample=tuple(tuple(x[:1] for x in side) for side in desc)
            original=dict(classes=names,coordinate_version='aligned/S0Q0/'+state.split+'/originals117',
                          winner=names[arr['originals'][0]])
            original.update({k:v[0] for k,v in zip(('scores','direct','raw','restored'),baseline,strict=True)})
            t=perf_counter()
            one=state.predict_one(iq[ix[0]],sample,original)
            row['one_s']=perf_counter()-t
            require(np.allclose(one['scores'],scores['native_refresh'][0],rtol=1.e-7,atol=1.e-7)
                    and np.allclose(one['direct'],scores['native_direct'][0],rtol=1.e-7,atol=1.e-7),
                    'Single-packet nomination differs')
        values.append(scores)
    for k in ARMS[len(BASE):]:
        v=np.concatenate([part[k] for part in values])
        arr[k],arr['old_'+k]=_decisions(v,names)
        if n:
            arr['new_'+k]=_decisions(v[:,6:],names[6:])[0]+6
        ref='orig_direct' if k=='native_direct' else 'originals'
        require(np.array_equal(arr['old_'+k],arr['old_'+ref]) and
                np.array_equal(arr[ref]<6,arr[k]<6),'Arrival adjustment crossed the group boundary')
        if k in ('native_direct','native_refresh'):
            arr['s_'+k]=v
    row.update(decision_s=perf_counter()-start,count=len(ids),
               changed=int((arr['originals']!=arr['native_refresh']).sum()))


def forward(cfg,rt,root,u):
    import torch
    reader,_,_=_freeze(cfg,rt)
    net=load_pgt2(cfg,rt,'cuda:0',aligned_run=cfg['aligned'])
    probe=np.random.default_rng(17).normal(size=(1,2,256)).astype(np.float32)
    require(all(np.isfinite(z).all() for side in describe(reader,net,probe) for z in side),
            'Bad frozen native extractor')
    cap=inputs(cfg,rt,root.parent/cfg['reference'],u)
    original,base,early=[folder(root.parent/cfg[k],u) for k in ('reference','source','cached')]
    for d in (original,base,early):
        meta=read(d/'complete.json')
        require(meta['capsule_id']==u['capsule_id'] and not meta['truth_read'] and
                not meta['query_fit'] and meta['model']==cfg['aligned'],'Different fixed evidence')
    out=folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    states=register(reader,net,cap,original,u,cfg['sessions'],out)
    all_ids=pilot.query_ids(cap,u,u['splits'][-1])
    index={key:i for i,key in enumerate(all_ids)}
    start=perf_counter()
    iq=observations(cap,u,all_ids,states[-1][0])
    features=describe(reader,net,iq)
    elapsed=perf_counter()-start
    print('FEATURES',u['rx'],len(iq),flush=True)
    rows=[]
    for state,row in states:
        n=row['n']
        names,sid=state.names,state.split
        ids=pilot.query_ids(cap,u,sid)
        pos=np.asarray([index[key] for key in ids])
        arr,baseline=sources((base,early),n,sid,names,ids)
        evaluate(state,row,ids,iq,features,pos,arr,baseline)
        if u['scope']=='open':
            flow.add_verifier(cfg,root,n,ids,names,sid,arr,cfg['arms'])
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez_compressed(f,ids=ids,names=names,sid=sid,**arr)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),row['changed'],flush=True)
    write(out/'complete.json',dict(rows=rows,query_s=elapsed,capsule_id=u['capsule_id'],
          model=cfg['aligned'],query_fit=False,truth_read=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args=p.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=pilot.verify,native_queue=True)
    elif args.op=='predict':
        require(args.path=='NATIVE' and 0<=args.index<len(cfg['units']),'Unexpected native row')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
