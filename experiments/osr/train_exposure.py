"""Source episode sampler. The auxiliary bank exposes membership but no transmitter labels."""
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.pamf_phase2_practical.io import read,require,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime,_freeze
from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features,head_columns
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from .exposure import features,evaluate
from .transfer import paired


def metadata_check(meta,role):
    fields = {'day_i','domain','rx_i'}
    if role=='L':
        fields.add('y')
    require(role in ('L','OE') and set(meta)==fields,'Forbidden source role or hidden label field')


def data(root,role,cfg,rt,path):
    directory = root/role
    m = read(directory/'manifest.json')
    require(m['status']=='STAR_REPRESENTATION_ROLE_COMPLETE' and m['role']==role
            and m['run_id']==cfg['source_bank'] and m['code_commit']==cfg['source_commit']
            and m['source_only'] and m['all_new_IQ_satellite'] and m['precision']=='FP32'
            and m['parent_F0_identity']['source_output']==rt['PAMF_sources'][str(cfg['seed'])]
            and m['dura_identity']['checkpoint']==rt['DURA']['checkpoint'],'Wrong source bank')
    with np.load(directory/'metadata.npz',allow_pickle=False) as a:
        metadata_check(a.files,role)
        meta=dict(a)
    if role=='L':
        require(np.array_equal(np.load(directory/'ids.npy'),read(rt['source_contract'])['role_ids']['L_s']),
                'L_s physical ID ordering mismatch')
    iq=np.load(directory/('received.npy' if path=='raw' else 'restored.npy'),mmap_mode='r')
    require(iq.shape==tuple(m['iq_shape']) and len(iq)==(6300 if role=='L' else 6134),'Wrong cache')
    return iq,meta


def sample(l,o,rng):
    left,right = [],[]
    for rx in [1,3,4,6,8]:
        for day in range(1,4):
            mask = (l['rx_i']==rx)&(l['day_i']==day)
            for c in range(6):
                left.extend(rng.choice(np.flatnonzero(mask&(l['y']==c)),24,replace=False))
            allowed = np.flatnonzero((o['rx_i']==rx)&(o['day_i']==day))
            right.extend(rng.choice(allowed,144,replace=False))
    require(len(set(left))==len(set(right))==2160,'Source record reuse')
    return np.array(left),np.array(right)


def tasks(known,outside,rx,day,y,rng,repeat):
    # Every 5-way task shares the same support day for the positive and both negative constructions.
    groups = {(r,d,c):np.flatnonzero((rx==r)&(day==d)&(y==c))
              for r in np.unique(rx) for d in (1,2,3) for c in range(6)}
    queries,sets = [],[]
    for i in range(len(y)):
        for j in range(repeat):
            r = rx[i] if j%2==0 or len(np.unique(rx))==1 else rng.choice(np.unique(rx[rx!=rx[i]]))
            d = rng.choice([v for v in (1,2,3) if v!=day[i]])
            order = [int(y[i]),*rng.permutation(np.flatnonzero(np.arange(6)!=y[i]))]
            sets.append([rng.choice(groups[r,d,c],5,replace=False) for c in order])
            queries.append(i)
    sets = np.asarray(sets)
    q = np.asarray(queries)
    require((day[sets]!=day[q,None,None]).all() and (y[q]==y[sets[:,0,0]]).all()
            and (y[q,None]!=y[sets[:,1:,0]]).all(),'Invalid counterfactual episode')
    def pair(bank):
        parts = []
        for i in range(0,len(q),16):
            block = sets[i:i+16].reshape(-1,5)
            probes = np.repeat(bank[q[i:i+16]],6,axis=0)
            parts.append(paired(probes,known[block]).reshape(-1,6,105))
        return np.concatenate(parts)
    a,b = pair(known),pair(outside)
    # The omitted class is the positive identity only for the negative panel.
    return a[:,:5],a[:,1:],b[:,1:]


def fit(pos,neg,oe,cfg):
    import copy
    torch.manual_seed(cfg['pair_seed'])
    inputs = np.concatenate([pos,neg])
    params = dict(mu=inputs.mean((0,1)),sd=np.maximum(inputs.std((0,1)),1e-5))
    p,n,o = [to_tensor((v-params['mu'])/params['sd'],'cuda:0',np.float32) for v in (pos,neg,oe)]
    control = nn.Sequential(nn.Linear(105,64),nn.ReLU(),nn.Linear(64,24),nn.ReLU(),nn.Linear(24,1)).cuda()
    models = [control,copy.deepcopy(control)]
    opt = torch.optim.AdamW([w for m in models for w in m.parameters()],lr=.002,weight_decay=.005)
    history = []
    for step in range(cfg['steps']):
        idx = torch.randint(len(p),(128,),device=p.device)
        losses = []
        opt.zero_grad(set_to_none=True)
        for arm,model in enumerate(models):
            negative = n[idx] if arm==0 else torch.cat((n[idx[:64]],o[idx[64:]]))
            logits = model(torch.cat([p[idx],negative])).squeeze(2)
            z = torch.logsumexp(logits,dim=1)-np.log(5.)
            membership = .5*(F.softplus(-z[:128]).mean()+F.softplus(z[128:]).mean())
            ranking = -logits[:128].log_softmax(1)[:,0].mean()
            losses.extend([membership,ranking])
        (losses[0]+losses[2]+.25*(losses[1]+losses[3])).backward()
        opt.step()
        history.append([float(l.detach()) for l in losses])
        if (step+1)%300==0:
            print('OE_STEP',cfg['path'],step+1,history[-1],flush=True)
    for tag,net in zip(('control','exposed'),models):
        for i in (0,2,4):
            params[f'{tag}_w{i}']=to_numpy(net[i].weight,np.float32)
            params[f'{tag}_b{i}']=to_numpy(net[i].bias,np.float32)
    require(np.isfinite(history).all() and all(np.isfinite(a).all() for a in params.values()),'Nonfinite model')
    return params,history


def run(path,config):
    cfg,rt,root = runtime(config)
    require(cfg['verifier']=='exposure' and path in cfg['paths'],'Wrong source job')
    out = root/('source-'+path)
    out.mkdir()
    start = perf_counter()
    reader,bridge,_ = _freeze(cfg,rt)
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    src = root.parent/cfg['source_bank']/'cache'
    x,l = data(src,'L',cfg,rt,path)
    z,o = data(src,'OE',cfg,rt,path)
    rng = np.random.default_rng(cfg['pair_seed'])
    ix,jx = sample(l,o,rng)
    rx,day,y = (l[k][ix] for k in ('rx_i','day_i','y'))
    require(np.array_equal(rx,o['rx_i'][jx]) and np.array_equal(day,o['day_i'][jx]),'Domain mismatch')
    def extract(iq):
        f,_ = orbit_features(reader,iq,'cuda:0',cfg['batch'],True)
        return features(bridge.transform(f,restored=path=='dura',old_columns=columns),f,iq).astype(np.float32)
    known,unknown = extract(x[ix]),extract(z[jx])
    print('SOURCE_BANKS',path,len(known),len(unknown),flush=True)
    def get(mask,repeat):
        return tasks(known[mask],unknown[mask],rx[mask],day[mask],y[mask],rng,repeat)
    params,hist = fit(*get(rx!=8,4),dict(cfg,path=path))
    with (out/'pair.npz').open('xb') as f:
        np.savez(f,**params)
    diagnostic = []
    for task in get(rx==8,2):
        scores = np.logaddexp.reduce(evaluate(task,params),axis=2)-np.log(5.)
        diagnostic.append((scores>=0).mean(1).tolist())
    write(out/'loss.json',hist)
    write(out/'frozen.json',dict(path=path,seed=cfg['pair_seed'],steps=len(hist),source=cfg['source_bank'],
          L_s_rows=1728,OE_rows=1728,OE_TX_read=False,held_rows_each=432,holdout_rx_index=8,
          held_acceptance_positive_negative_OE=diagnostic,parent=cfg['parent'],target_reads=0,query_reads=0,
          train_seconds=perf_counter()-start,source_gpu_mib=torch.cuda.max_memory_reserved()/2**20))
    print('FROZEN_EXPOSURE',path,diagnostic,flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
    os.execv(sys.executable,[sys.executable,'-u','-m','experiments.osr.gallery_predict',*sys.argv[1:]])
