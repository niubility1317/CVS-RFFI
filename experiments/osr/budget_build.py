"""One-time supplement to the RX1-20 open panel. No query IQ, truth or ground IQ."""
from pathlib import Path
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import read, write, require
from .budget_interface import R02, R97, FIRST, STAGES, check, original, published
from .build import eligible, read_member, full_members, rows
from .target_exclusion import target_references


def build(c, project):
    check(c)
    require(c['build_support'] and c['run_id']==FIRST,'First registration only')
    runs=project/'runs'
    dest=runs/FIRST/'open_capsule'
    dest.mkdir(exist_ok=False)
    base,m=original(runs)
    cfg=project/'releases'/(R02+'-release')/'configs'
    plan=read(cfg/'osr_r01_builder.json')
    mix=read(cfg/'pamf_phase2_practical_mixture_20261028.json')
    mix['receiver_seed']=plan['receiver_seed']
    pool={k:plan[k] for k in ('scene_seed','channel_seed')}
    observe=published(project,c,'data').observe
    rx,day=c['receiver'],plan['support_day']
    require(day=='2021_03_08' and plan['query_days']==['2021_03_15','2021_03_23']
            and len(mix['scenarios'])==6,'Expected disjoint dates and six practical scenarios')
    # Builder-only ID mapping. Do not export query identity, role or geometry.
    mapping=read(runs/R02/'private/mapping.json')
    kept={v['opaque_id']:tuple(v['key']) for v in mapping if v['role']=='support'}
    reserved={v['opaque_id'] for v in mapping if 'opaque_id' in v}
    require(len(kept)==130 and len(reserved)==1858 and all(v['key'][2]!=day
            for v in mapping if v['role']=='query'),'Wrong parent allocation')
    old={}
    for sid in m['split_ids']:
        with np.load(base/(sid+'.npz'),allow_pickle=False) as f:
            require(f['capsule_id'].item()==m['capsule_id'] and f['split_id'].item()==sid,
                    'Wrong K5 delta')
            ids,x=f['ids'],f['iq']
            for i,name in enumerate(f['names'].tolist()):
                part=slice(i*5,i*5+5)
                old[name]=list(zip(ids[part].tolist(),x[part],strict=True))
    roster=list(old)
    require(roster==plan['old']+plan['arrival'] and len(roster)==26
            and not set(roster)&set(plan['excluded']+plan['permanent'])
            and {u for bank in old.values() for u,_ in bank}==set(kept),'Changed registered identities')
    past=target_references(project/'Dataset_WigSig',roster,rx,day)
    raw=read_member(full_members(project/'data/raw_full_wisig_eq_20261029',[day],[rx])[rx,day])
    pick=np.random.default_rng(c['support_seed'])
    token=np.random.default_rng(c['opaque_seed'])
    metadata=[]
    counts=[]
    for name in roster:
        samples=raw['data'][raw['node_list'].index(name)]
        mask=rows(past[name]) if name in past else None
        available=eligible(samples,mask)
        previous=[kept[uid] for uid,_ in old[name]]
        keys=[key[-1] for key in previous]
        require(all(key[:4]==(rx,name,day,1) for key in previous)
                and len(set(keys))==5 and np.isin(keys,available).all(),'Parent support mismatch')
        extra=np.setdiff1d(available,keys)
        counts.append(len(extra))
        require(len(extra)>=15,'Insufficient unused target support for '+name)
        for index in pick.choice(extra,15,replace=False):
            key=(rx,name,day,1,int(index))
            uid=token.bytes(16).hex()
            require(uid not in reserved,'Opaque ID collision')
            reserved.add(uid)
            x,desc=observe(samples[index].T,mix['scenarios'],sid=uid,session=f'rx:{rx}/day:{day}',
                           pool=pool,mixture=mix,compensate=True)
            require(x.shape==(2,256) and x.dtype==np.float32 and np.isfinite(x).all(),'Bad received IQ')
            old[name].append((uid,x))
            metadata.append(dict(key=key,opaque_id=uid,role='support',**desc))
    require(len(metadata)==len({tuple(v['key']) for v in metadata})==390
            and len(reserved)==2248,'Duplicate support or inconsistent count')
    start=0
    for n,sid in zip(STAGES,c['splits'],strict=True):
        ids,x=zip(*(row for name in roster[start:n] for row in old[name]),strict=True)
        np.savez(dest/(sid+'.npz'),ids=ids,iq=np.stack(x),names=roster[start:n],
                 y=np.repeat(np.arange(start,n),20),split_id=sid,capsule_id=c['capsule'])
        start=n
    write(runs/FIRST/'private/extra_support.json',metadata)
    audit=dict(status='VALIDATED_ONCE',protocol_schema='p2_min_v1',capsule_id=c['capsule'],
               split_ids=c['splits'],rx=rx,support_day=day,support=520,kept=130,extra=390,
               minimum_available_after_exclusions=int(min(counts)),overlap=0,query_parent=m['capsule_id'],
               original_queries=1728,new_query_observations=0,ground_payloads=0,alignment=m['alignment'])
    write(runs/FIRST/'builder_report.json',audit)
    write(dest/'manifest.json',dict(m,split_ids=c['splits'],k=20,capsule_id=c['capsule'],
                                   query_parent=m['capsule_id']))
    print('ENROLLMENT_READY',audit,flush=True)


if __name__=='__main__':
    build(read(sys.argv[1]),Path.cwd().parents[1])
