"""Offline target-only clean pairing and independent truth-last scoring."""
import sys
from pathlib import Path

import numpy as np

from experiments.pamf_phase2_practical.io import read,require,write


def before_channel(iq):
    from leo_practical.channel import normalize_input
    x = np.asarray(iq,np.float32)
    require(x.shape==(2,256) and np.isfinite(x).all(),'Expected full WiSig eq1 record')
    z,_ = normalize_input(x[0].astype(np.float64)+1j*x[1].astype(np.float64))
    return np.stack((z.real,z.imag)).astype(np.float32)


def build(cfg,root):
    from .build import full_members,read_member
    from .predict import check
    practical = root.parent/cfg['practical_run']
    cap,out = practical/'capsule',root/'capsule'
    base = read(cap/'manifest.json')
    check(base,dict(cfg,paired_clean=False,capsule=cfg['practical_capsule'],splits=cfg['practical_splits']))
    days = ['2021_03_08','2021_03_15','2021_03_23']
    rx = cfg['receiver']
    require(rx=='1-20','Wrong clean receiver')
    keys = [(v['role'],v['opaque_id'],v['key']) for v in read(practical/'private/mapping.json')
            if v['role'] in ('support','query')]
    require(len(keys)==len({tuple(k) for _,_,k in keys})==len({i for _,i,_ in keys})==1858,
            'Pairing must be one-to-one')
    members = full_members(root.parents[1]/'data/raw_full_wisig_eq_20261029',days,[rx])
    waves = {'support':{},'query':{}}
    for day in days:
        data = read_member(members[rx,day])
        for role,uid,(r,tx,d,eq,i) in keys:
            if d!=day:
                continue
            require(r==rx and eq==1 and (role=='support')==(day==days[0]),'Wrong role or receiver')
            x = data['data'][data['node_list'].index(tx)][i].T
            waves[role][uid] = before_channel(x)
        del data
    out.mkdir()
    for role in waves:
        require(len(waves[role])==(130 if role=='support' else 1728),'Incomplete view')
    for sid,new in zip(cfg['practical_splits'],cfg['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as b:
            iq = np.stack([waves['support'].pop(i) for i in b['ids']])
            np.savez(out/(new+'.npz'),ids=b['ids'],iq=iq,y=b['y'],names=b['names'],
                     split_id=new,capsule_id=cfg['capsule'])
    with np.load(cap/'query.npz',allow_pickle=False) as b:
        iq = np.stack([waves['query'].pop(i) for i in b['ids']])
        np.savez(out/'query.npz',ids=b['ids'],iq=iq)
    require(not any(waves.values()),'Unpaired packet')
    write(out/'manifest.json',dict(base,capsule_id=cfg['capsule'],split_ids=cfg['splits'],
                                   single_leo_observation=False,input_view='paired_clean'))
    write(root/'built.json',dict(source=cfg['practical_run'],support=130,query=1728,overlap=0,
          receiver=rx,days=days,normalization='pre-overlay RMS',extra_channel=False))
    print('CLEAN_PAIRED',130,1728,rx,flush=True)


def paired_counts(y,n,p,q):
    known = y<n
    result = {}
    for key,mask in [('B',known),('C',known),('A',known),('R',~known)]:
        def event(v):
            pred,score = v
            hit,accept = pred==y,score>=0
            return {'B':hit,'C':accept,'A':accept&hit,'R':~accept}[key]
        a,b = event(p),event(q)
        result[key] = dict(gain=int((mask&~a&b).sum()),loss=int((mask&a&~b).sum()),
                           total=int(mask.sum()))
    return result


def score(cfg,root):
    from .score import metrics
    from .cohort_offset import SPACE,ARMS
    require(cfg['arm']=='exact_offset','Frozen R67 arm required')
    views = ('practical','clean')
    reference = root.parent/cfg['baseline_run']/'osr'
    stages = cfg['stages']
    for path in [root/'osr',reference,root/'clean',root/'practical']:
        done = read(path/'complete.json')
        require(done['truth_read'] is False and done['query_fit'] is False and
                done['module']==(SPACE if path.name=='osr' else 'R88/neighbor') and
                done['parent']==cfg['parent'] and done['model_seed']==cfg['seed'] and
                [r['classes'] for r in done['records']]==stages,'Missing blind predictions')
    # Validate and freeze every prediction in memory before joining any labels.
    values,names = {},{}
    ids = None
    for view in views:
        gate = root/'osr' if view=='clean' else reference
        splits = cfg['splits'] if view=='clean' else cfg['practical_splits']
        for n,sid in zip(stages,splits,strict=True):
            with np.load(gate/f'pred-{n}.npz',allow_pickle=False) as g, \
                 np.load(root/view/f'pred-{n}.npz',allow_pickle=False) as a:
                if ids is None:
                    ids = a['ids']
                require(len(set(ids))==len(ids)==1728 and np.array_equal(ids,a['ids']) and
                        np.array_equal(ids,g['ids']) and str(a['split'])==str(g['split'])==sid and
                        a['names'].tolist()==g['names'].tolist()==names.setdefault(n,a['names'].tolist())
                        and str(g['space'])==SPACE and tuple(g['arms'])==ARMS and str(a['arm'])=='neighbor',
                        'Unpaired or wrong prediction')
                pred,s = a['y'],g['score'][:,ARMS.index(cfg['arm'])]
                require(pred.shape==s.shape==ids.shape and np.isfinite(s).all() and
                        ((pred>=0)&(pred<n)).all(),'Unusable predictions')
                values[view,n] = pred,s
    truth = read(root.parent/cfg['practical_run']/'private/truth.json')
    records = truth['queries']
    require([i['id'] for i in records]==ids.tolist() and
            all(names[n]==truth['roster'][:n] for n in stages),'Truth or roster mismatch')
    y = np.array([i['y'] for i in records])
    groups = {'all':np.ones(len(y),bool)}
    for key in ['day','scene']:
        x = np.array([i[key] for i in records])
        for v in np.unique(x):
            groups[key+'/'+v] = x==v
    groups.update({'TX/'+tx:y==c for c,tx in enumerate(truth['roster'])})
    rows,changes,devices = [],[],[]
    for group,mask in groups.items():
        previous,last = {},0
        for n in stages:
            pair = []
            for view in views:
                pred,s = (x[mask] for x in values[view,n])
                pair.append((pred,s))
                m = metrics(y[mask],n,pred,s,truth['near'][str(n)],last,previous.get(view),stages[-1])
                row = dict(view=view,classes=n,group=group,**m)
                (devices if group.startswith('TX/') else rows).append(row)
                previous[view] = s>=0,pred==y[mask]
                if group=='all':
                    print('SCORED',view,n,*[round(100*m[k],4) for k in ('B','C','A','R','H','auc')],flush=True)
            changes.append(dict(group=group,classes=n,**paired_counts(y[mask],n,*pair)))
            last = n
    out = root/'summary'
    out.mkdir()
    for name,content in [('metrics',rows),('changes',changes),('devices',devices)]:
        write(out/(name+'.json'),content)
    write(out/'status.json',dict(run_id=cfg['run_id'],status='SCORED',method='R88/neighbor',
          gate='R67/exact_offset',receiver=cfg['receiver'],views=list(views),stages=stages,
          paired_query=len(ids),paired_support=130,metrics=len(rows),devices=len(devices),
          truth_after_predictions=True,query_fit=False))
    print('SCORED_PAIRED',len(rows),len(devices),flush=True)


if __name__=='__main__':
    action,config = sys.argv[1:]
    cfg = read(config)
    root = Path.cwd().parents[1]/'runs'/cfg['run_id']
    {'build':build,'score':score}[action](cfg,root)
