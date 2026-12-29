"""Matched Stage 2 enrollment and inference. No simulation or truth access."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.pamf_phase2_practical.io import read,require,write
from experiments.pamf_phase2_practical.fast_transfer import to_numpy
from .predict import check,take
from .rffi_compare import check_query,export_prediction
from .rffi_ground import tensor
from .rffi_models import augment,encode,cpar_calibrate,distance,spectrum
from .rffi_ho import knn

VIEWS = ('practical','clean')


def inputs(cfg,project,view):
    if view=='practical':
        base = project/'runs'/cfg['aligned_run']/'open_capsule'
        c = cfg
        head = project/'runs'/cfg['classifier_ref']/view
    else:
        require(view=='clean','Unexpected paired route')
        base = project/'runs'/cfg['clean_run']/'capsule'
        head = base.parent/view
        c = dict(cfg,paired_clean=True,capsule='osr-dev-rx1-20-clean-20261227-v1',
                 splits=[f'osr-dev-20261227-clean-k5-c{n}' for n in cfg['stages']])
        del c['aligned_run']
    check(read(base/'manifest.json'),c)
    done = read(head/'complete.json')
    require(done['module']=='R88/neighbor' and done['path']==view and done['input_path']=='S0Q0'
            and not done['query_fit'] and not done['truth_read'] and done['model_seed']==c['seed']
            and done['parent']==c['parent'],'Invalid R88 source')
    return c,base,head


def register(row,nets,x,n,cfg):
    if row=='ho':
        bank = nets[0](x)[0].reshape(n,5,-1)
        def threshold(k):
            values = []
            for j in range(5):
                others = [l for l in range(5) if l!=j]
                values.append(knn(bank[:,j],bank[:,others],k)[1])
            return torch.quantile(torch.cat(values),.90)
        return dict(bank=bank,tau=threshold(15),tau5=threshold(5))
    if row=='cpar':
        # Common random numbers for clean/practical calibration. LOSO drops all views of a shot.
        torch.manual_seed(cfg['seed']+n)
        profile=cfg['cpar'].get('profile','paper')
        weak = encode(nets[0],augment(x,8,False,profile)).view(n,5,8,-1)
        mixed = encode(nets[0],augment(x,16,True,profile)).view(n,5,16,-1)
        p,scale,tau = cpar_calibrate(weak,mixed,cfg['cpar'])
        return dict(p=p,scale=scale,tau=tau)
    head,sia = nets
    spec = spectrum(x)
    db = spec.view(n,5,*spec.shape[1:]).mean(1)
    loo = (5*db.repeat_interleave(5,0)-spec)/4
    tau = torch.quantile((encode(sia,spec)-encode(sia,loo)).norm(dim=1),.9)
    centers = F.normalize(encode(head[:-1],spec).view(n,5,-1).mean(1),dim=1)
    return dict(bank=sia(db),center=centers,tau=tau)


def representations(row,nets,x):
    if row=='ho':
        return torch.cat([nets[0](a)[0] for a in x.split(256)]),None
    if row=='cpar':
        return encode(nets[0],x),None
    spec = spectrum(x)
    return encode(nets[1],spec),encode(nets[0][:-1],spec)


def decide(row,nets,state,z,extra,name,n):
    ii = torch.arange(len(z),device=z.device)
    tau = state['tau']
    if row=='ho':
        p,d = knn(z,state['bank'])
        p5,d5 = knn(z,state['bank'],5)
        return {'HoRFFI':(p,tau-d),'R88+Ho':(name,tau-d),'Ho-k5':(p5,state['tau5']-d5)}
    if row=='cpar':
        d = distance(z,state['p'],state['scale'])
        best,p = d.min(1)
        return {'CPAR':(p,tau-best),'R88+CPAR':(name,tau-best),'CPAR-claim':(name,tau-d[ii,name])}
    d = (z[:,None]-state['bank'][None]).norm(dim=2)
    p = (F.normalize(extra)@state['center'].T).argmax(1)
    result = {'R88+SIA':(name,tau-d[ii,name]),'JR-NCM':(p,tau-d[ii,p])}
    if n==6:
        original = nets[0][-1](extra).argmax(1)
        result['JR-original6'] = original,tau-d[ii,original]
    return result


def predict_table(path,qids,names,sid,values):
    arms = list(values)
    p,s = export_prediction(torch.stack([v[0] for v in values.values()]),
                            torch.stack([v[1] for v in values.values()]))
    require(p.shape==s.shape==(len(arms),1728) and np.isfinite(s).all()
            and p.min()>=0 and p.max()<len(names),'Invalid prediction')
    with path.open('xb') as f:
        np.savez(f,ids=qids,names=names,split=sid,arms=arms,y=p,score=s)


@torch.no_grad()
def transfer(row,cfg,project,out,nets):
    allstates,meta = {},[]
    prefixes = {}
    for view in VIEWS:
        c,cap,head = inputs(cfg,project,view)
        names,ids,blocks = [],[],[]
        for n,sid in zip(c['stages'],c['splits'],strict=True):
            with np.load(cap/(sid+'.npz'),allow_pickle=False) as b:
                add,tx,iq = take(b,c,sid,len(names),n,ids)
            ids.extend(add)
            names.extend(tx)
            blocks.append(iq)
            pair = (ids.copy(),names.copy())
            require(pair==prefixes.setdefault(n,pair) and len(set(names))==n,'Unpaired enrollment IDs')
            state = register(row,nets,tensor(np.concatenate(blocks)),n,c)
            require(all(torch.isfinite(t).all() for t in state.values()),'Invalid bank')
            file=out/f'{view}-{n}.pt'
            with file.open('xb') as f:
                torch.save(dict(names=names,ids=ids,split=sid,**state),f)
            meta.append(dict(view=view,n=n,tau=float(state['tau']),bytes=file.stat().st_size,
                             tau5=float(state['tau5']) if 'tau5' in state else None))
            allstates[view,n]=state
    write(out/'registered.json',meta)
    reference = None
    for view in VIEWS:
        c,cap,head = inputs(cfg,project,view)
        with np.load(cap/'query.npz',allow_pickle=False) as b:
            check_query(b,ids)
            qids = b['ids']
            if reference is None:
                reference = qids
            require(np.array_equal(qids,reference),'Clean/practical query order mismatch')
            z,extra = representations(row,nets,tensor(b['iq']))
        for n,sid in zip(c['stages'],c['splits'],strict=True):
            names = prefixes[n][1]
            with np.load(head/f'pred-{n}.npz',allow_pickle=False) as pred:
                require(str(pred['arm'])=='neighbor' and str(pred['split'])==sid and
                        np.array_equal(pred['ids'],qids) and pred['names'].tolist()==names,
                        'Unmatched frozen R88')
                name = torch.tensor(pred['y'].tolist(),device=z.device,dtype=torch.long)
            state = allstates[view,n]
            values = decide(row,nets,state,z,extra,name,n)
            predict_table(out/f'{view}-{n}.npz',qids,names,sid,values)
            print('P2_FROZEN',row,view,n,len(qids),flush=True)
