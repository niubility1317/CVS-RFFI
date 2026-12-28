"""Isolated construction of a second window of the same channel realization."""
from pathlib import Path
import sys
import pickle
import zipfile

import numpy as np

from .io import read,write,require
from .data import observe
from .full_data import full_members


def build(cfg,rt,root,u):
    require(u['mode']=='aligned','No regeneration of historical inputs')
    project=Path(rt['project'])
    sys.path[:0]=[str(project/'releases'/(cfg['aligned']+'-release')),str(Path(rt['phase1_release'])/'code')]
    from tail import ResidualChannel
    if u['scope']=='closed':
        from .scalr_aligned_data import build as bank
        bank(cfg,rt,root,u,tail=ResidualChannel)
        return
    # Only the builder sees the physical mapping. No truth file is opened.
    source=root.parent/cfg['open_source']
    release=project/'releases'/(cfg['open_source']+'-release')
    plan=read(release/'configs/osr_r01_builder.json')
    mix=read(release/'configs/pamf_phase2_practical_mixture_20261028.json')
    mix['receiver_seed']=plan['receiver_seed']
    pool={k:plan[k] for k in ('channel_seed','scene_seed')}
    old=source/'capsule'
    meta=read(old/'manifest.json')
    require(meta['phase2_data_status']=='VALIDATED_ONCE' and meta['protocol_schema']=='p2_min_v1'
            and meta['split_ids']==u['parent_splits'] and meta['receiver']==u['rx'],'Unexpected original OSR split')
    dest=root/'open_capsule'
    dest.mkdir(exist_ok=False)
    keys=[(r['opaque_id'],r['key']) for r in read(source/'private/mapping.json')
          if r['role'] in ('support','query')]
    days=[plan['support_day']]+plan['query_days']
    members=full_members(project/'data/raw_full_wisig_eq_20261029',days,[u['rx']])
    views={}
    for file in u['parent_splits']+['query']:
        with np.load(old/(file+'.npz'),allow_pickle=False) as a:
            views.update(zip(a['ids'].tolist(),a['iq'],strict=True))
    require(len(views)==len(keys)==len({tuple(x[1]) for x in keys})==1858,'Physical ID collision')
    received={}
    for day in days:
        path,name=members[u['rx'],day]
        with zipfile.ZipFile(path) as z,z.open(name) as stream:
            data=pickle.load(stream)
        for uid,(rx,tx,date,eq,i) in keys:
            if date!=day:
                continue
            require(rx==u['rx'] and eq==1,'Mismatched record')
            raw=data['data'][data['node_list'].index(tx)][i].T
            received[uid],_=observe(raw,mix['scenarios'],sid=uid,session=f'rx:{rx}/day:{day}',
                          pool=pool,mixture=mix,compensate=True,paired_tail=(ResidualChannel,views[uid]))
        del data
    require(set(received)==set(views),'Incomplete registration or query')
    for sid,prev in zip(u['splits']+['query'],u['parent_splits']+['query'],strict=True):
        with np.load(old/(prev+'.npz'),allow_pickle=False) as a:
            x=np.stack([received.pop(k) for k in a['ids']])
            require(np.isfinite(x).all(),'Invalid aligned IQ')
            fields={} if sid=='query' else dict(y=a['y'],names=a['names'],split_id=sid,capsule_id=u['capsule_id'])
            np.savez(dest/(sid+'.npz'),ids=a['ids'],iq=x,**fields)
    write(dest/'manifest.json',dict(meta,split_ids=u['splits'],capsule_id=u['capsule_id'],alignment=cfg['alignment']))
    write(root/'builder_reports/1-20.json',dict(alignment=cfg['alignment'],status='VALIDATED_ONCE',
          capsule_id=u['capsule_id'],count=len(keys)))
    print('ALIGNED',u['rx'],len(keys),flush=True)
