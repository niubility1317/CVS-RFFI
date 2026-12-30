"""Create only the missing March 1 observations for a separate 40-packet verification bank."""
from pathlib import Path
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from .budget_interface import FIRST,TWO_DAYS,R02,STAGES,check,original,panel,published,support


RUN='20261230-phase2-osr-budget-wisig-s2026092701-r264'


def config(c):
    check(c)
    require(panel(c)==TWO_DAYS and c['osr_shots']==40 and c['supplement_run']==RUN
            and c['osr_capsule']==RUN+':RX1-20' and c['osr_splits']==[f'osr-24-r264-k40-c{n}' for n in STAGES]
            and (c['extra_seed'],c['extra_id_seed'])==(2026123015,2026123016)
            and c['build_supplement']==(c['run_id']==RUN),'Wrong supplemental support contract')


def join(primary,addition):
    require(len(primary)==len(addition) and len(primary)>0 and len(primary)%20==0,
            'Expected two balanced K20 inputs')
    return np.concatenate((primary.reshape(-1,20,*primary.shape[1:]),
                           addition.reshape(-1,20,*addition.shape[1:])),axis=1).reshape(
                           -1,*primary.shape[1:])


def build(project,c):
    from .build import full_members,read_member,rows,eligible
    from .target_exclusion import target_references
    config(c)
    require(c['build_supplement'],'Create the new observations only once')
    runs=project/'runs'
    dest=runs/RUN/'open_capsule'
    dest.mkdir(exist_ok=False)
    _,ref=original(runs)
    first=runs/FIRST/'open_capsule'
    m=read(first/'manifest.json')
    require(m['protocol_schema']=='p2_min_v1' and m['phase2_data_status']=='VALIDATED_ONCE'
            and m['capsule_id']==FIRST+':RX1-20' and m['k']==20 and m['query_parent']==ref['capsule_id']
            and m['split_ids']==[f'osr-24-r244-k20-c{n}' for n in STAGES],'Wrong March 8 parent')
    cfg=project/'releases'/(R02+'-release')/'configs'
    plan=read(cfg/'osr_r01_builder.json')
    mix=read(cfg/'pamf_phase2_practical_mixture_20261028.json')
    mix['receiver_seed']=plan['receiver_seed']
    pool={k:plan[k] for k in ('scene_seed','channel_seed')}
    observe=published(project,c,'data').observe
    rx,day=c['receiver'],c['dates'][1]
    roster=plan['old']+plan['arrival']
    require(day=='2021_03_01' and day not in plan['query_days'] and
            len(set(roster))==26 and not set(roster)&set(plan['permanent']+plan['excluded']),
            'Wrong enrollment allocation')
    sources=read(runs/R02/'private/mapping.json')+read(runs/FIRST/'private/extra_support.json')
    march=read(runs/TWO_DAYS/'private/extra_support.json')
    reserved={r['opaque_id'] for r in sources+march if 'opaque_id' in r}
    keys={r['opaque_id']:r['key'] for r in sources+march if r['role']=='support'}
    require(len(reserved)==2508 and len(keys)==780 and len(march)==260
            and all(r['key'][2]!=day for r in sources),'Original ID or day conflict')
    protected=target_references(project/'Dataset_WigSig',roster,rx,day)
    data=read_member(full_members(project/'data/raw_full_wisig_eq_20261029',[day],[rx])[rx,day])
    pick=np.random.default_rng(c['extra_seed'])
    token=np.random.default_rng(c['extra_id_seed'])
    all_ids=[]
    added=[]
    available=[]
    start=0
    for j,(n,sid,tx,ids,y,x) in enumerate(support(runs,c)):
        old_sid=m['split_ids'][j]
        with np.load(first/(old_sid+'.npz'),allow_pickle=False) as f:
            require(str(f['capsule_id'])==m['capsule_id'] and str(f['split_id'])==old_sid
                    and f['names'].tolist()==tx==roster[start:n] and np.array_equal(f['y'],y),
                    'Mismatched per-name March 8 records')
            old=f['ids'].reshape(-1,20)
            obs=f['iq'].reshape(-1,20,2,256)
        records=[]
        for i,name in enumerate(tx):
            held=ids.reshape(-1,20)[i]
            require(np.array_equal(old[i,:10],held[:10]) and
                    all(keys[k][:4]==[rx,name,'2021_03_08',1] for k in old[i]) and
                    all(keys[k][:4]==[rx,name,day,1] for k in held[10:]),
                    'Different receiver, dates or record order')
            records.extend(zip(old[i,10:].tolist(),obs[i,10:],strict=True))
            blocked=[keys[k][4] for k in held[10:]]
            samples=data['data'][data['node_list'].index(name)]
            valid=eligible(samples,rows(protected[name]) if name in protected else None)
            require(len(set(blocked))==10 and np.isin(blocked,valid).all(),'Wrong March 1 support')
            free=np.setdiff1d(valid,blocked)
            available.append(len(free))
            require(len(free)>=10,'Insufficient new target records')
            for index in pick.choice(free,10,replace=False):
                uid=token.bytes(16).hex()
                require(uid not in reserved,'Opaque ID collision')
                reserved.add(uid)
                iq,info=observe(samples[index].T,mix['scenarios'],sid=uid,session=f'rx:{rx}/day:{day}',
                                pool=pool,mixture=mix,compensate=True)
                require(iq.dtype==np.float32 and iq.shape==(2,256) and np.isfinite(iq).all(),'Bad received IQ')
                records.append((uid,iq))
                added.append(dict(key=(rx,name,day,1,int(index)),role='support',opaque_id=uid,**info))
        more,signals=zip(*records,strict=True)
        full=join(ids,np.asarray(more))
        all_ids.extend(full.tolist())
        name=c['osr_splits'][j]
        np.savez(dest/(name+'.npz'),names=tx,ids=full,iq=join(x,np.stack(signals)),split_id=name,
                 capsule_id=c['osr_capsule'],y=np.repeat(np.arange(start,n),40))
        start=n
    require(len(all_ids)==len(set(all_ids))==1040 and len(added)==len({r['key'] for r in added})==260,
            'Repeated supplemental enrollment')
    write(dest.parent/'private/extra_support.json',added)
    write(dest.parent/'builder_report.json',dict(status='VALIDATED_ONCE',protocol_schema='p2_min_v1',
          capsule_id=c['osr_capsule'],split_ids=c['osr_splits'],rx=rx,dates=c['dates'],support=1040,
          classifier_support=520,kept=780,extra=260,minimum_available_after_exclusions=min(available),
          overlap=0,query_parent=ref['capsule_id'],original_queries=1728,new_query_observations=0,
          ground_payloads=0,alignment=m['alignment']))
    write(dest/'manifest.json',dict(m,k=40,capsule_id=c['osr_capsule'],split_ids=c['osr_splits'],
                                    dates=c['dates'],classifier_capsule=c['capsule']))
    print('ENROLLMENT_READY',c['osr_capsule'],len(all_ids),min(available),flush=True)


def gallery(runs,c):
    config(c)
    d=runs/RUN/'open_capsule'
    m=read(d/'manifest.json')
    require(m['phase2_data_status']=='VALIDATED_ONCE' and m['protocol_schema']=='p2_min_v1' and
            m['capsule_id']==c['osr_capsule'] and m['split_ids']==c['osr_splits'] and m['k']==40 and
            m['classifier_capsule']==c['capsule'] and m['alignment']['window']==[24,280] and
            m['query_parent']==original(runs)[1]['capsule_id'] and not m['query_fit_access'] and
            m['single_leo_observation'] and not m['clean_source_runtime_access'],'Unexpected verification support')
    seen=set()
    for j,(n,sid,tx,ids,y,x) in enumerate(support(runs,c)):
        key=c['osr_splits'][j]
        with np.load(d/(key+'.npz'),allow_pickle=False) as f:
            full,iq=f['ids'],f['iq']
            require(str(f['split_id'])==key and str(f['capsule_id'])==m['capsule_id']
                    and f['names'].tolist()==tx and np.array_equal(f['y'],np.repeat(y,2))
                    and np.array_equal(full.reshape(-1,40)[:,:20].ravel(),ids)
                    and np.array_equal(iq.reshape(-1,40,2,256)[:,:20].reshape(-1,2,256),x)
                    and len(set(full)-seen)==len(full)==len(tx)*40 and iq.shape==(len(full),2,256)
                    and np.isfinite(iq).all(),'Wrong verifier or classifier enrollment')
        seen.update(full)
        yield n,key,tx,full,iq


if __name__=='__main__':
    build(Path.cwd().parents[1],read(sys.argv[1]))
