"""Support-only similarity diagnostic. Run from the published paired R124 environment."""
from pathlib import Path
import json
import numpy as np


def descriptions(f,extra,received):
    from experiments.osr import six_response as layers
    first,second,_=layers.branch.BLOCKS
    stop=layers.branch.WIDTH
    yield 'time_cov',extra[:,:first]
    yield 'pa_cov',extra[:,first:first+second]
    yield 'cross_cov',extra[:,first+second:stop]
    flat=layers.WIDTH
    field=extra[:,stop:stop+2*flat]
    z=extra[:,stop+2*flat:].reshape(len(extra),layers.patch.CHANNELS,64)
    yield 'time_grid',z[:,:layers.branch.T]
    yield 'pa_grid',z[:,layers.branch.T:]
    yield 'local_time',np.diff(z[:,:layers.branch.T],axis=-1)
    yield 'local_pa',np.diff(z[:,layers.branch.T:],axis=-1)
    yield 'patch',layers.patch.patches(z,True)
    yield 'anchored',layers.anchor.anchored(received,field,True)
    for k in ('z_id','sig_views','t_emb','f_emb','pa_local'):
        yield 'native_'+k,f[k]


def support_data(cfg,rt,u):
    from experiments.pamf_phase2_practical.io import read,require
    from experiments.pamf_phase2_practical.scalr_dual import inputs,folder
    ref=Path(rt['project'])/'runs'/cfg['reference']
    cap=inputs(cfg,rt,ref,u)
    sid=u['splits'][-1]
    split=read(cap/'splits'/(sid+'.json'))
    require(u['pool']=='P01' and u['scope']=='closed' and split['protocol_schema']=='p2_min_v1'
            and split['phase2_data_status']=='VALIDATED_ONCE' and split['split_id']==sid
            and split['capsule_id']==u['capsule_id'] and split['new_count']==20 and split['k']==5,
            'Unsupported diagnosis')
    rows=np.array(split['support_indices'],dtype=int)
    ids=np.load(cap/'ids.npy',allow_pickle=False,mmap_mode='r')
    require(len(set(rows))==len(rows)==130 and min(rows)>=0 and max(rows)<len(ids),'Wrong enrolled IDs')
    with np.load(folder(ref,u)/'raw/local-20.npz',allow_pickle=False) as z:
        require(np.array_equal(z['ids'],ids[rows]) and np.array_equal(z['y'],np.arange(130)//5)
                and np.array_equal(z['names'],split['registered_classes']),'Wrong physical registration')
    return np.load(cap/'received.npy',allow_pickle=False,mmap_mode='r')[rows]


def main():
    import torch
    from experiments.osr import six_response as layers
    from experiments.pamf_phase2_practical.io import require,activate
    from experiments.pamf_phase2_practical.scalr_shared_run import context
    from experiments.pamf_phase2_practical.scalr_dual import load_pgt2,restore
    from experiments.pamf_phase2_practical.trisig_source import load
    from experiments.pamf_phase2_practical.scalr_corroborate_run import check
    cfg,rt,_=context('configs/pamf_phase2_scalr_originals_20261230.json')
    check(cfg)
    torch.set_num_threads(1)
    activate(rt)
    reader=load(rt,cfg['seed'],'cpu')['reader']
    net=load_pgt2(cfg,rt,'cpu',aligned_run=cfg['aligned'])
    print('P01_SUPPORT_START',flush=True)
    for u in cfg['units']:
        if u['scope']!='closed':
            continue
        observed=support_data(cfg,rt,u)
        for route,iq in [('direct',observed),('pagr',restore(net,observed,32))]:
            f,extra=layers.encode(reader,iq,'cpu',32)
            for name,x in descriptions(f,extra,iq):
                z=np.asarray(x,dtype=float).reshape(len(iq),-1)
                norm=np.linalg.norm(z,axis=1,keepdims=True)
                require(np.isfinite(z).all() and norm.min()>1.e-10,'Invalid support features')
                z=z/norm
                g=z@z.T
                data=g[np.triu_indices(len(iq),1)].tolist()
                print('GRAM',u['rx'],route,name,z.shape[1],json.dumps(data,separators=(',',':')),flush=True)
    print('P01_SUPPORT_DONE',flush=True)


if __name__=='__main__':
    main()
