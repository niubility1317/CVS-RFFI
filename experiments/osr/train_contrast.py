"""Fit source transforms and issue blind predictions on disjoint source devices."""
import os
import sys
from time import perf_counter
import numpy as np
import torch

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime,_freeze
from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features,head_columns
from .train_exposure import data,sample
from .exposure import Exposure,features,ARMS as OLD_ARMS
from .contrast_space import ContrastSpace,compact,fit_bank,ARMS


def novel_public(src,rt,cfg,path):
    m = read(src/'novel/manifest.json')
    pub = read(read(src/'complete.json')['config']['novel_public_root']+'/manifest.json')
    require(pub['data_status']=='VALIDATED_ONCE' and pub['capsule_id']==cfg['novel_capsule']
            and pub['split_id']==cfg['novel_split'] and pub['role']=='source_heldout_validation'
            and m['status']=='STAR_REPRESENTATION_ROLE_COMPLETE' and m['role']=='novel'
            and m['run_id']==cfg['source_bank'] and m['code_commit']==cfg['source_commit']
            and m['count']==3150 and m['source_only'] and m['all_new_IQ_satellite']
            and m['dura_identity']['checkpoint']==rt['DURA']['checkpoint'],'Wrong held-device source role')
    with np.load(src/'novel/metadata.npz',allow_pickle=False) as meta:
        require(set(meta.files)=={'rx_i','day_i','domain'},'Unexpected held-device label field')
        indices = np.flatnonzero((meta['rx_i']==8)&(meta['day_i']!=1))
    require(len(indices)==420,'Held scope differs')
    file = 'received.npy' if path=='raw' else 'restored.npy'
    return np.load(src/'novel'/file,mmap_mode='r')[indices],np.load(src/'novel/ids.npy')[indices]


def run(path,config):
    cfg,rt,root = runtime(config)
    require(cfg['verifier']=='contrast' and path in cfg['paths'],'Wrong fit configuration')
    out = root/('source-'+path)
    out.mkdir()
    start = perf_counter()
    reader,bridge,_ = _freeze(cfg,rt)
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    src = root.parent/cfg['source_bank']/'cache'
    x,l = data(src,'L',cfg,rt,path)
    z,o = data(src,'OE',cfg,rt,path)
    ix,jx = sample(l,o,np.random.default_rng(cfg['pair_seed']))
    rx,day,y = (l[k][ix] for k in ('rx_i','day_i','y'))
    require(np.array_equal(rx,o['rx_i'][jx]) and np.array_equal(day,o['day_i'][jx]),'Domain mismatch')
    def extract(iq):
        f,_ = orbit_features(reader,iq,'cuda:0',cfg['batch'],True)
        return features(bridge.transform(f,restored=path=='dura',old_columns=columns),f,iq).astype(np.float32)
    train = rx!=8
    known = compact(extract(x[ix[train]]))
    aux = compact(extract(z[jx[train]]))
    t0 = perf_counter()
    params = fit_bank(known,aux,rx[train],y[train])
    require(np.isfinite(params['basis']).all() and np.isfinite(params['prior']).all(),'Nonfinite fit')
    with (out/'basis.npz').open('xb') as f:
        np.savez(f,**params)
    prior = root.parent/cfg['diagnostic_parent']/('source-'+path)
    frozen = read(prior/'frozen.json')
    require(frozen['parent']==cfg['parent'] and frozen['path']==path and frozen['seed']==cfg['pair_seed']
            and frozen['target_reads']==frozen['query_reads']==0 and frozen['source']==cfg['source_bank']
            and not frozen['OE_TX_read'] and frozen['holdout_rx_index']==8,'Wrong frozen R08 diagnostic')
    with np.load(prior/'pair.npz',allow_pickle=False) as f:
        old = dict(f)
    write(out/'frozen.json',dict(path=path,seed=cfg['pair_seed'],source=cfg['source_bank'],
          L_s_rows=int(train.sum()),OE_rows=int(train.sum()),OE_TX_read=False,held_rows_each=432,
          holdout_rx_index=8,parent=cfg['parent'],target_reads=0,query_reads=0,
          solve_seconds=perf_counter()-t0,train_seconds=perf_counter()-start,
          prior=params['prior'].tolist(),source_gpu_mib=torch.cuda.max_memory_reserved()/2**20))
    print('FROZEN_SPACE',path,params['prior'].mean((0,2)).tolist(),flush=True)
    supp = np.concatenate([np.flatnonzero((rx==8)&(day==1)&(y==i))[:5] for i in range(6)])
    check = np.flatnonzero((rx==8)&(day!=1))
    require(len(supp)==30 and not np.intersect1d(supp,check).size and len(check)==288,'Wrong source split')
    f = extract(x[ix[supp]]).reshape(6,5,21,320)
    states = [ContrastSpace.register(f,params=params),Exposure.register(f,params=old)]
    names = ['r09_'+k for k in ARMS]+['r08_'+k for k in OLD_ARMS]
    def predict(tag,iq,ids):
        feat = extract(iq)
        s = np.column_stack([model.scores(feat)[0] for model in states])
        require(np.isfinite(s).all() and len(set(ids))==len(s),'Invalid held-device output')
        with (out/(tag+'.npz')).open('xb') as file:
            np.savez(file,ids=ids,scores=s,arms=names)
    predict('known',x[ix[check]],np.load(src/'L/ids.npy')[ix[check]])
    predict('auxiliary',z[jx[check]],np.load(src/'OE/ids.npy')[jx[check]])
    # This is the first novel input access. Both verifiers are frozen for this path.
    iq,ids = novel_public(src,rt,cfg,path)
    predict('novel',iq,ids)
    write(out/'blind.json',dict(path=path,counts=[288,288,420],truth_read=False,arms=names))
    print('HELD_PREDICTED',path,288,288,420,flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
    os.execv(sys.executable,[sys.executable,'-u','-m','experiments.osr.gallery_predict',*sys.argv[1:]])
