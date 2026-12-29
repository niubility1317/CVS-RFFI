"""R102. Fit a common reliability on the active roster before any query read."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import scalr_continuity_run as prior
from . import scalr_transfer_run as src
from .scalr_dual import folder, inputs
from .scalr_shared_run import context
from .milkr.scalr_paired_metric import selections
from .milkr.scalr_trust import Trust, combine
from .io import read, write, require
from .r42_suite_worker import _decisions


MODULE = 'experiments.pamf_phase2_practical.scalr_trust_run'
SOURCE = '20261230-phase2-scalr-continuity-wisig-s2026092701-r101'
BASE = prior.ALL[:-4]
ALL = (*BASE,'trust_old','trust','before0','after0','before1','after1')


def check(cfg):
    baseline = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_continuity_20261230.json')
    prior.check(baseline)
    require(cfg['source_pair']==SOURCE==baseline['run_id'] and cfg['paths']==['TRUST']
            and cfg['arms']==list(ALL) and cfg['primary']=='trust' and
            all(cfg[k]==baseline[k] for k in ('parent','parent_commit','seed','source_data','open_source',
                'reference','aligned','shots','alignment','sessions','units','gate','osr','cached','recipe',
                'prior','links')), 'Unexpected front end, verifier or comparison')


def build(cfg,rt,cap,u,dirs,out,rule):
    seen,names,states = [],[],[]
    d0,d1,d2,d3 = dirs
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        tick = perf_counter()
        parent = src.enrolled(d0,cap,u,n,sid,seen,names)
        h = parent.raw.methods[-1]
        names,seen = list(h.names), list(h.ids)
        require(names[:6]==rt['old_classes'] and h.fixed==rule, 'Wrong source rule')
        metric = prior.Transfer.load(d1/f'metric-{n}.npz',parent)
        angle = prior.Steering.load(d2/f'steer-{n}.npz',metric)
        old = prior.Continuity.load(d3/f'continuity-{n}.npz',angle)
        load_s = perf_counter()-tick
        tick = perf_counter()
        model = Trust.fit(old)
        elapsed = perf_counter()-tick
        dst = out/f'trust-{n}.npz'
        model.save(dst)
        model = Trust.load(dst,old)
        checks = {key:Trust.fit(old,take).weight for key,take in selections(h.y,6) if key!='joint'}
        checks['trust_old'] = checks.pop('anchor')
        checks['trust'] = model.weight
        row = dict(n=n,sid=sid,load_s=load_s,fit_s=elapsed,state_bytes=dst.stat().st_size,
                   direct_logp=float(model.logits[0]),pagr_logp=float(model.logits[1]),
                   paired_weight=model.weight,old_weight=checks['trust_old'])
        states.append((model,row,checks))
        print('REGISTERED',n,len(seen),model.weight,flush=True)
    return states


def reference(d,n,sid,ids,names):
    with np.load(d/f'pred-{n}.npz',allow_pickle=False) as z:
        require(str(z['sid'])==sid and np.array_equal(z['ids'],ids)
                and np.array_equal(z['names'],names),'Wrong frozen packet order')
        arr = {k+a:z[k+a] for k in (('','old_','new_') if n else ('','old_')) for a in BASE}
        native,paired = z['s_native'],z['s_continuity']
        for values,arm in [(native,'native'),(paired,'continuity')]:
            require(np.array_equal(_decisions(values,names)[0],arr[arm]),'Different nomination')
    return arr,native,paired


def forward(cfg,rt,root,u):
    import torch
    rule = prior.angle.smoke(cfg,rt)
    cap = inputs(cfg,rt,root.parent/cfg['reference'],u)
    dirs = [folder(root.parent/cfg[k],u) for k in ('reference','cached','prior','source_pair')]
    out = folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    for d in dirs:
        m = read(d/'complete.json')
        require(m['capsule_id']==u['capsule_id'] and not m['truth_read'] and
                not m['query_fit'] and m['model']==cfg['aligned'],'Incompatible frozen parent')
    states = build(cfg,rt,cap,u,dirs,out,rule)
    tick = perf_counter()
    allids = src.query_ids(cap,u,u['splits'][-1])
    lookup = {v:i for i,v in enumerate(allids)}
    views = prior.read_features(dirs[1],cap,u,allids)
    shared = perf_counter()-tick
    rows = []
    for net,row,weights in states:
        n,sid = row['n'],row['sid']
        names = net.previous.previous.parent.base.raw.methods[-1].names
        ids = src.query_ids(cap,u,sid)
        tick = perf_counter()
        arr,direct,paired = reference(dirs[-1],n,sid,ids,names)
        for key,w in weights.items():
            score = combine(direct,paired,w)
            arr[key],arr['old_'+key] = _decisions(score,names)
            if n:
                arr['new_'+key] = _decisions(score[:,6:],names[6:])[0]+6
            if key=='trust':
                arr['s_trust'] = score
        row['decision_s'] = perf_counter()-tick
        i = lookup[ids[0]]
        sample = [{k:v[i:i+1] for k,v in path.items()} for path in views]
        tick = perf_counter()
        one = net.predict_one(*sample)
        row['one_s'] = perf_counter()-tick
        require(np.allclose(one['scores'],arr['s_trust'][0],rtol=1.e-7,atol=1.e-7)
                and np.allclose(one['direct'],direct[0],rtol=1.e-7,atol=1.e-7)
                and np.allclose(one['paired_scores'],paired[0],rtol=1.e-7,atol=1.e-7),
                'Single-packet replay changed')
        if u['scope']=='open':
            prior.add_verifier(cfg,root,n,ids,names,sid,arr,ALL)
        with (out/f'pred-{n}.npz').open('xb') as dest:
            np.savez(dest,ids=ids,names=names,sid=sid,**arr)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),flush=True)
    write(out/'complete.json',dict(rows=rows,query_s=shared,capsule_id=u['capsule_id'],
          model=cfg['aligned'],truth_read=False,query_fit=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args = p.parse_args()
    cfg,rt,root = context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==src.prev.LEGACY,'Source mismatch')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=src.verify)
    elif args.op=='predict':
        require(args.path=='TRUST' and 0<=args.index<len(cfg['units']),'Wrong dispatch')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
