"""One-time supplement to the RX1-20 open panel. No query IQ, truth or ground IQ."""
from pathlib import Path
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import read, write, require
from .budget_interface import R02, FIRST, TWO_DAYS, STAGES, check, original, published
from .build import eligible, read_member, full_members, rows
from .target_exclusion import target_references


def two_dates(c,project):
    """Keep the first two K5 blocks intact. Replace only the last two with an earlier day."""
    check(c)
    require(c['build_support'] and c['run_id']==TWO_DAYS,'New support only for R246')
    runs=project/'runs'
    parent=runs/FIRST
    dest=runs/TWO_DAYS/'open_capsule'
    dest.mkdir(exist_ok=False)
    _,reference=original(runs)
    m=read(parent/'open_capsule/manifest.json')
    split=[f'osr-24-r244-k20-c{n}' for n in STAGES]
    require(m['protocol_schema']=='p2_min_v1' and m['phase2_data_status']=='VALIDATED_ONCE'
            and m['capsule_id']==FIRST+':RX1-20' and m['split_ids']==split and m['k']==20
            and m['query_parent']==reference['capsule_id'] and m['alignment']['window']==[24,280],
            'Wrong one-day control')
    cfg=project/'releases'/(R02+'-release')/'configs'
    plan=read(cfg/'osr_r01_builder.json')
    mix=read(cfg/'pamf_phase2_practical_mixture_20261028.json')
    mix['receiver_seed']=plan['receiver_seed']
    pool={k:plan[k] for k in ('scene_seed','channel_seed')}
    observe=published(project,c,'data').observe
    rx,day=c['receiver'],c['dates'][1]
    roster=plan['old']+plan['arrival']
    require(day not in plan['query_days']+[plan['support_day']] and len(set(roster))==26
            and not set(roster)&set(plan['excluded']+plan['permanent']),'Dates or transmitters overlap')
    ids=read(runs/R02/'private/mapping.json')+read(parent/'private/extra_support.json')
    reserved={r['opaque_id'] for r in ids if 'opaque_id' in r}
    keys={r['opaque_id']:r['key'] for r in ids if r['role']=='support'}
    require(len(reserved)==2248 and len(keys)==520 and all(r['key'][2]!=day for r in ids),
            'Previously used date or unaligned IDs')
    previous=target_references(project/'Dataset_WigSig',roster,rx,day)
    raw=read_member(full_members(project/'data/raw_full_wisig_eq_20261029',[day],[rx])[rx,day])
    rng=np.random.default_rng(c['support_seed'])
    token=np.random.default_rng(c['opaque_seed'])
    start=0
    added=[]
    retained=[]
    available=[]
    for n,old_sid,sid in zip(STAGES,split,c['splits'],strict=True):
        with np.load(parent/'open_capsule'/(old_sid+'.npz'),allow_pickle=False) as f:
            require(str(f['split_id'])==old_sid and str(f['capsule_id'])==m['capsule_id']
                    and f['names'].tolist()==roster[start:n]
                    and np.array_equal(f['y'],np.repeat(np.arange(start,n),20)), 'Wrong parent history')
            prior=f['ids'].reshape(-1,20)
            iq=f['iq'].reshape(-1,20,2,256)
        records=[]
        for i,name in enumerate(roster[start:n]):
            keep=prior[i,:10].tolist()
            require(all(keys[t][:4]==[rx,name,c['dates'][0],1] for t in keep),'Wrong day or identity')
            retained.extend(keep)
            records.extend(zip(keep,iq[i,:10],strict=True))
            samples=raw['data'][raw['node_list'].index(name)]
            free=eligible(samples,rows(previous[name]) if name in previous else None)
            available.append(len(free))
            require(len(free)>=10,'Target day lacks available registrations')
            for index in rng.choice(free,10,replace=False):
                uid=token.bytes(16).hex()
                require(uid not in reserved,'Repeated opaque ID')
                reserved.add(uid)
                x,meta=observe(samples[index].T,mix['scenarios'],sid=uid,session=f'rx:{rx}/day:{day}',
                               pool=pool,mixture=mix,compensate=True)
                require(x.shape==(2,256) and x.dtype==np.float32 and np.isfinite(x).all(),'Invalid IQ')
                added.append(dict(key=(rx,name,day,1,int(index)),opaque_id=uid,role='support',**meta))
                records.append((uid,x))
        tok,x=zip(*records,strict=True)
        np.savez(dest/(sid+'.npz'),names=roster[start:n],ids=tok,iq=np.stack(x),split_id=sid,
                 y=np.repeat(np.arange(start,n),20),capsule_id=c['capsule'])
        start=n
    require(len(set(retained))==len(retained)==len(added)==len({r['key'] for r in added})==260,
            'Unexpected duplicate support')
    write(dest.parent/'private/extra_support.json',added)
    write(dest.parent/'private/retained_ids.json',retained)
    audit=dict(status='VALIDATED_ONCE',protocol_schema='p2_min_v1',capsule_id=c['capsule'],
               split_ids=c['splits'],rx=rx,dates=c['dates'],support=520,kept=260,extra=260,
               minimum_available_after_exclusions=min(available),overlap=0,query_parent=m['query_parent'],
               original_queries=1728,new_query_observations=0,ground_payloads=0,alignment=m['alignment'])
    write(dest.parent/'builder_report.json',audit)
    write(dest/'manifest.json',dict(m,split_ids=c['splits'],dates=c['dates'],capsule_id=c['capsule']))
    print('ENROLLMENT_READY',audit,flush=True)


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
    cfg=read(sys.argv[1])
    (two_dates if 'dates' in cfg else build)(cfg,Path.cwd().parents[1])
