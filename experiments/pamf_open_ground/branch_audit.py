"""Frozen six-class PAMF branch measurements, with no learned readout."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import threshold, ranking, unit
from .model import capture, WIDTHS, NAMES
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .synthetic import FRESH, schedule, synthesize
from .worker import SCENES, array, tensor


ROWS=['audit_'+str(SEED+i) for i in range(3)]
FIELDS=["native","head","residual","time","spectrum","pa","reference","sig","sig1","sig2","sig3","sig_add","before_sig","t2_stats","t2_windows"]


def validate(cfg):
    require(cfg['rows']==ROWS and cfg['epochs']==cfg['steps']==0 and cfg['source_run']==SOURCE_RUN and
            cfg['fields']==FIELDS and cfg['simulations']==FRESH and cfg['role']=='V',
            'Wrong frozen audit')


def head_basis(weight):
    require(weight.shape==(6,160),'Six-class E50 weights required')
    _,s,v=torch.linalg.svd(F.normalize(weight.double(),dim=1),full_matrices=False)
    require(bool(s[-1]>1.e-7),'Rank deficient classifier')
    return v.contiguous()


def decompose(parts,z,h,add,basis):
    require(h.ndim==3 and h.shape[0]==len(z) and add.shape==z.shape and z.shape==(len(h),160),
            'Wrong sequence input or output')
    x=F.normalize(z.double(),dim=1)
    head=x@basis.T
    residual=x-head@basis
    result=dict(native=z,head=head.float(),residual=residual.float(),**dict(zip(NAMES,parts.split(WIDTHS,dim=1))))
    for j,v in enumerate(result['sig'].split(112,dim=1),1):
        result['sig'+str(j)]=v
    result.update(sig_add=add,before_sig=z-add,t2_stats=torch.cat((h.mean(2),h.std(2,unbiased=False)),1),
                  t2_windows=F.adaptive_avg_pool1d(h,4).flatten(1))
    require(list(result)==FIELDS and all(v.ndim==2 and len(v)==len(z) for v in result.values()),
            'Invalid branch matrix')
    return result


@torch.no_grad()
def extract(reader,basis,iq,*,check=False):
    chunks={name:[] for name in FIELDS}
    pred=[]
    for i in range(0,len(iq),128):
        x=tensor(iq[i:i+128])
        cached=[]
        hook=reader.sequence_pool.register_forward_hook(lambda mod,inputs,output:cached.append((inputs[0],output)))
        try:
            parts,z,logits=capture(reader,x)
        finally:
            hook.remove()
        require(len(cached)==1 and logits.shape==(len(x),6) and bool(torch.isfinite(logits).all()),
                'Missing signature or default classifier')
        if check:
            plain=reader.features(x)
            require(torch.equal(plain,z) and torch.equal(reader.classify_features(plain),logits),
                    'Capture changed original features or logits')
        h,add=cached[0]
        for key,v in decompose(parts,z,h,add,basis).items():
            chunks[key].append(v)
        pred.append(logits.argmax(1))
    values={k:array(torch.cat(v)) for k,v in chunks.items()}
    require(all(np.isfinite(v).all() for v in values.values()),'Nonfinite features')
    return values,array(torch.cat(pred))


def path(row):
    root=Path.cwd()
    return root.parents[1]/'runs'/root.name.removesuffix('-release')/row


@torch.no_grad()
def run(row):
    require(row in ROWS,'Unexpected row')
    start=perf_counter()
    out=path(row)
    out.mkdir()
    project=Path.cwd().parents[1]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seed=int(row.split('_')[-1])
    rt,c,files=ground_context(project)
    rt['PAMF_sources']={str(seed):str(project/'runs'/SOURCE_RUN/'F'/
        f'main_split-repl-shuffled_time-3view-s{seed}'/'source')}
    reader=frozen(rt,c,'cuda:0',seed=seed)
    basis=head_basis(reader.core.id_backbone.cls_head.weight)
    x,order,_,_=source_rows(files,c,'L_s')
    labeled,_=extract(reader,basis,x[order.ravel()],check=True)
    dimensions={k:a.shape[1] for k,a in labeled.items()}
    taus={k:threshold(a.reshape(15,6,70,-1)) for k,a in labeled.items()}
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),taus['native'],dimensions,flush=True)
    write(out/'freeze.json',dict(row=row,seed=seed,source=SOURCE_RUN,epochs=50,updates=11100,
          params=232993,held=[],trained=list(range(6)),base_updates=0,thresholds=taus,widths=dimensions,
          source_only=True,U_reads=0,target_reads=0))
    print('FROZEN',row,flush=True)
    v,order,rx,day=source_rows(files,c,'V')
    views=[]
    for scene in SCENES:
        ix=order[:,:,:300 if scene=='clean' else 20].ravel()
        iq=v[ix] if scene=='clean' else simulate(v,ix,rx,day,c['role_ids']['V'],scene)
        features,pred=extract(reader,basis,iq,check=True)
        with (out/(scene+'.npz')).open('xb') as f:
            np.savez(f,ids=np.asarray(c['role_ids']['V'])[ix],pred=pred,**features)
        views.append([scene,len(ix)])
        print('SOURCE_PRED',row,scene,len(ix),round(perf_counter()-start,2),flush=True)
    for sd in FRESH:
        after,before=synthesize(sd,'blend',True,return_clean=True)
        for tag,iq in [('before',before),('after',after)]:
            z,_=extract(reader,basis,iq.reshape(-1,2,256),check=True)
            with (out/f'{tag}_{sd}.npz').open('xb') as f:
                np.savez(f,**z)
        print('SIMULATED',row,sd,flush=True)
    write(out/'predicted.json',dict(row=row,views=views,validation_updates=0,default_logit_max_change=0.,
          simulations=FRESH,seconds=perf_counter()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          peak_mib=torch.cuda.max_memory_reserved()/2**20))


def score_radio(z,sd,tau,pooled):
    from .field_teacher import partition
    z=unit(z.astype(float))
    out=[]
    for a,b,s,k,u in schedule(sd,30):
        if pooled:
            left,right=partition(a,b)
            c=unit(z[left].mean((0,2)))[k]
            probe=unit(z[right].mean((0,2)))
        else:
            c=unit(z[a,k,:5].mean(1))
            probe=z[b,:,s+5]
        known=probe[k]@c.T
        other=probe[u]@c.T
        pos=known.max(1)
        neg=other.max(1)
        good=known.diagonal()
        hit=(good==pos)/(known==pos[:,None]).sum(1)
        auc,oscr,c10=ranking(pos,neg,hit)
        pair=((good>other.diagonal())+.5*(good==other.diagonal())).mean()
        out.append([auc,oscr,c10,hit.mean(),(neg<tau).mean(),((pos>=tau)*hit).mean(),pair])
    return dict(zip(['auc','oscr','ccr10','closed6','R','A','pair'],np.mean(out,axis=0).tolist()),episodes=len(out))


def score(row):
    from .score import run as score_source
    torch.set_num_threads(1)
    out=path(row)
    model=read(out/'freeze.json')
    pred=read(out/'predicted.json')
    require(row in ROWS and pred['simulations']==FRESH and pred['row']==model['row']==row and
            model['seed']==int(row.split('_')[1]) and model['base_updates']==model['target_reads']==0
            and pred['views']==[[s,27000 if s=='clean' else 1800] for s in SCENES],
            'Incomplete frozen row')
    scores={}
    for sd in FRESH:
        for tag in ('before','after'):
            with np.load(out/f'{tag}_{sd}.npz',allow_pickle=False) as f:
                require(set(f.files)==set(FIELDS),'Missing simulation branch')
                for k in FIELDS:
                    z=f[k].reshape(6,36,11,model['widths'][k])
                    for task in ([tag,'pooled'] if tag=='before' else [tag]):
                        v=score_radio(z,sd,model['thresholds'][k],task=='pooled')
                        scores.setdefault(str(sd),{}).setdefault(k,{})[task]=v
        print('VIRTUAL_SCORED',row,sd,flush=True)
    write(out/'virtual_scores.json',scores)
    score_source(row)


if __name__=='__main__':
    (score if len(sys.argv)>2 and sys.argv[2]=='score' else run)(sys.argv[1])
