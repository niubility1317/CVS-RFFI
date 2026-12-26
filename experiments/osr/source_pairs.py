"""Source-only verifier training. Replace this process before opening a registration capsule."""
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.data import observe
from experiments.pamf_phase2_practical.scalr_pilot import runtime,_freeze
from experiments.pamf_phase2_practical.r42_suite_worker import _restore,orbit_features,head_columns
from experiments.pamf_phase2_practical.features import load_G
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from .transfer import paired,features,classify


def indices(rx,day,y,rng,repeat):
    groups = {(int(r),int(d),int(c)):np.flatnonzero((rx==r)&(day==d)&(y==c))
              for r in np.unique(rx) for d in np.unique(day) for c in range(6)}
    q,sets,match,cross = [],[],[],[]
    for i in range(len(y)):
        for j in range(repeat):
            r = int(rx[i])
            if len(np.unique(rx))>1 and j%2:
                r = int(rng.choice(np.unique(rx[rx!=r])))
            d = int(rng.choice(np.unique(day[day!=day[i]])))
            neg = (int(y[i])+int(rng.integers(1,6)))%6
            # Same probe, support day and receiver for both sides of the binary comparison.
            for c in (int(y[i]),neg):
                q.append(i)
                sets.append(rng.choice(groups[r,d,c],5,replace=False))
                match.append(c==y[i])
                cross.append(r!=rx[i])
    q,sets = np.asarray(q),np.stack(sets)
    require((day[q,None]!=day[sets]).all() and not (q[:,None]==sets).any(),'Pair overlap')
    return q,sets,np.array(match,dtype=np.float32),np.array(cross)


def examples(bank,rx,day,y,rng,repeat,diagnostic=False):
    q,sets,label,cross = indices(rx,day,y,rng,repeat)
    n = len(rx)
    # bank = clean followed by one source-derived satellite view of the same rows.
    view = np.ones(len(q)//2,dtype=int) if diagnostic else rng.integers(0,2,len(q)//2)
    q = q+np.repeat(view,2)*n
    sets = sets+np.repeat(view,2)[:,None]*n
    a = np.concatenate([paired(bank[q[i:i+64]],bank[sets[i:i+64]]) for i in range(0,len(q),64)])
    require(np.isfinite(a).all(),'Invalid source relations')
    return a,label,dict(pairs=len(q),positive=int(label.sum()),cross_rx=int(cross.sum()),
                       cross_day=len(q),satellite=int((q>=n).sum()))


def fit(train,y,cfg):
    import torch
    import torch.nn as nn
    torch.manual_seed(cfg['pair_seed'])
    params = dict(mu=train.mean(0),sd=np.maximum(train.std(0),1e-5))
    x = to_tensor((train-params['mu'])/params['sd'],'cuda:0',np.float32)
    target = to_tensor(y,'cuda:0',np.float32)
    linear = nn.Linear(x.size(1),1).cuda()
    model = nn.Sequential(nn.Linear(x.size(1),64),nn.ReLU(),nn.Linear(64,24),nn.ReLU(),nn.Linear(24,1)).cuda()
    opt = torch.optim.AdamW([*linear.parameters(),*model.parameters()],lr=.002,weight_decay=.005)
    history = []
    for step in range(cfg['steps']):
        index = torch.randint(len(x),(256,),device=x.device)
        opt.zero_grad(set_to_none=True)
        losses = [nn.functional.binary_cross_entropy_with_logits(m(x[index]).flatten(),target[index]) for m in (linear,model)]
        sum(losses).backward()
        opt.step()
        history.append([float(l.detach()) for l in losses])
        if (step+1)%200==0:
            print('PAIR_STEP',step+1,history[-1],flush=True)
    for key,m in [('lin_',linear),('0',model[0]),('2',model[2]),('4',model[4])]:
        for letter,a in [('w',m.weight),('b',m.bias)]:
            params[key+letter if key=='lin_' else letter+key]=to_numpy(a,np.float32)
    require(all(np.isfinite(a).all() for a in params.values()),'Nonfinite pair weights')
    return params,history


def run(path,config):
    import torch
    cfg,rt,root = runtime(config)
    require(cfg['verifier'] in ('transfer','representation') and path in cfg['paths'],'Wrong source job')
    out = root/('source-'+path)
    out.mkdir()
    start = perf_counter()
    reader,bridge,_ = _freeze(cfg,rt)
    engine = load_G(rt,'cuda:0') if path=='dura' else None
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def extract(iq):
        if engine is not None:
            iq = _restore(engine,iq,'cuda:0',cfg['batch'],True)
        f,_ = orbit_features(reader,iq,'cuda:0',cfg['batch'],True)
        return features(bridge.transform(f,restored=engine is not None,old_columns=columns),f,iq)

    require(np.isfinite(extract(np.random.default_rng(90).normal(size=(2,2,256)).astype('f'))).all(),
            'Source smoke failed')
    print('SOURCE_PATH_PASS',path,flush=True)
    from experiments.cric_dura_comparison.source_iq import aligned_source_iq
    c = read(rt['source_contract'])
    src = Path(rt['source_cache'])
    require(read(src/'source_contract.json')==c,'F0 source contract mismatch')
    with np.load(src/'L_s_metadata.npz',allow_pickle=False) as m:
        require(m['ids'].tolist()==c['role_ids']['L_s'],'Wrong L_s order')
        rx,day,y = (m[k].astype(int) for k in ('rx_i','day_i','y'))
    clean,binding = aligned_source_iq(src,'L_s',c['role_ids']['L_s'])
    rng = np.random.default_rng(cfg['pair_seed'])
    subset = np.concatenate([rng.choice(np.flatnonzero((rx==r)&(day==d)&(y==j)),24,replace=False)
                             for r in (1,3,4,6,8) for d in (1,2,3) for j in range(6)])
    require(len(set(subset))==2160,'Duplicate source identity record')
    mix=read('configs/pamf_phase2_practical_mixture_20261028.json')
    mix['receiver_seed']=cfg['source_receiver_seed']
    pool=dict(scene_seed=cfg['source_scene_seed'],channel_seed=cfg['source_channel_seed'])
    sat = np.stack([observe(clean[i],mix['scenarios'],sid=c['role_ids']['L_s'][i],
            session=f'source:{rx[i]}/{day[i]}',pool=pool,mixture=mix)[0] for i in subset])
    print('SOURCE_VIEWS',path,len(subset),flush=True)
    if cfg['verifier']=='representation':
        from .channel_repr import fit as learn
        direct = clean[subset]
        if engine is not None:
            direct,sat = [_restore(engine,v,'cuda:0',cfg['batch'],True) for v in (direct,sat)]
        hist,diag = learn(direct,sat,y[subset],rx[subset],day[subset],cfg,out)
        write(out/'loss.json',hist)
        write(out/'frozen.json',dict(path=path,seed=cfg['repr_seed'],steps=len(hist),**diag,
            holdout_rx_index=8,train_seconds=perf_counter()-start,
            source_gpu_mib=torch.cuda.max_memory_reserved()/2**20,parent=cfg['parent'],
            target_reads=0,query_reads=0,source_binding=binding['binding']))
        print('FROZEN_ENCODER',path,diag,flush=True)
        return
    bank = np.concatenate([extract(clean[subset]),extract(sat)]).astype(np.float32)
    def build(mask,diagnostic):
        select = subset[mask]
        return examples(bank[np.tile(mask,2)],rx[select],day[select],y[select],rng,
                        2 if diagnostic else 8,diagnostic)
    train,label,audit = build(rx[subset]!=8,False)
    params,history = fit(train,label,cfg)
    with (out/'pair.npz').open('xb') as f:
        np.savez(f,**params)
    # Diagnostic only, never select a step, checkpoint or threshold from this receiver.
    test,truth,held = build(rx[subset]==8,True)
    acc = [float(((s>=0)==truth).mean()) for s in classify(test,params)]
    write(out/'loss.json',history)
    write(out/'frozen.json',dict(path=path,seed=cfg['pair_seed'],steps=len(history),L_s_rows=1728,
          holdout_rx_index=8,held_rows=432,training=audit,diagnostic=held,accuracy=acc,
          train_seconds=perf_counter()-start,source_gpu_mib=torch.cuda.max_memory_reserved()/2**20,
          parent=cfg['parent'],target_reads=0,query_reads=0,source_binding=binding['binding']))
    print('FROZEN_MATCH_MODEL',path,acc,flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
    os.execv(sys.executable,[sys.executable,'-u','-m','experiments.osr.gallery_predict',*sys.argv[1:]])
