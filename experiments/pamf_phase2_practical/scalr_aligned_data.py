"""Offline WiSig builder. Only replace the numerical latency of the physical channel."""
from pathlib import Path
import sys
import numpy as np

from .data import identity, observe
from .episodic_io import observation_id, query_complement
from .io import read, write, require


def build(cfg,rt,root,u,*,tail=None):
    parent=Path(rt['data_root'])
    plans=read(parent.parents[1]/'releases'/(parent.name+'-release')/'runtime.json')
    full=read(Path(plans['input_release_root'])/'runtime.json')
    sys.path.insert(0,str(Path(full['phase1_release'])/'code'))
    from leo_practical.channel import stable_seed
    rx,episode=u['rx'],u['episode']
    source=Path(plans['input_data_root'])/'builder_only/pool'/rx
    prev=parent/'capsules'/u['pool']/episode/rx
    meta=read(prev/'manifest.json')
    require(meta['capsule_id']==':'.join([parent.name,u['pool'],episode,rx])
            and meta['phase2_data_status']=='VALIDATED_ONCE' and meta['protocol_schema']=='p2_min_v1',
            'Wrong physical split')
    with np.load(source/'records.npz',allow_pickle=False) as records:
        ids,days=records['physical_ids'],records['days']
    order=np.random.default_rng(stable_seed(full['bank_order_seed'],episode,rx)).permutation(len(ids))
    with np.load(parent/'builder_only/partition'/rx/'partition.npz',allow_pickle=False) as z:
        require(np.array_equal(ids,z['physical_ids']),'Wrong physical table')
        take=order[z['pool_indices'][order]==plans['physical_pools'].index(u['pool'])]
    keys=ids[take].astype(str)
    old_ids=[observation_id(s,full['run_id']+':'+episode) for s in keys.tolist()]
    require(len(set(keys))==len(take)==meta['received_count'] and
            np.array_equal(np.load(prev/'ids.npy',allow_pickle=False),old_ids),'Wrong observation order')
    dest=root/'capsules'/u['pool']/episode/rx
    dest.mkdir(parents=True,exist_ok=False)
    for part in ('splits','stage_rows','support_labels'):
        (dest/part).mkdir()
    capsule=':'.join([root.name,u['pool'],episode,rx])
    raw=np.load(source/'raw_iq.npy',mmap_mode='r',allow_pickle=False)
    mix=read(full['mixture_config'])
    spec,=[s for s in full['episodes'] if s['id']==episode]
    bank=np.lib.format.open_memmap(dest/'received.npy',mode='w+',dtype=np.float32,shape=(len(take),2,256))
    counts={s['id']:0 for s in mix['scenarios']}
    old_bank=np.load(prev/'received.npy',mmap_mode='r',allow_pickle=False) if tail else None
    for j,index in enumerate(take):
        session=f"rx:{rx}/day:{full['dates'][int(days[index])]}"
        bank[j],info=observe(raw[index],mix['scenarios'],sid=str(keys[j]),session=session,
                             pool=spec,mixture=mix,compensate=True,
                             paired_tail=(tail,old_bank[j]) if tail else None)
        counts[info['scenario']]+=1
        if (j+1)%5000==0:
            print('GENERATED',rx,j+1,flush=True)
    require(np.isfinite(bank).all(),'Invalid received IQ')
    bank.flush()
    del bank
    obs=np.asarray([observation_id(s,capsule) for s in keys.tolist()])
    require(len(set(obs))==len(take),'Duplicate observation')
    np.save(dest/'ids.npy',obs,allow_pickle=False)
    for n,old,sid in zip(cfg['sessions'],u['parent_splits'],u['splits'],strict=True):
        split=read(prev/'splits'/(old+'.json'))
        require(split.pop('split_id')==old and split['capsule_id']==meta['capsule_id'] and
                split['k']==5 and split['new_count']==n,'Bad stage')
        split['capsule_id']=capsule
        require(sid==identity(split),'Different planned split')
        rows=np.load(prev/'stage_rows'/f'N{n:02d}.npy',allow_pickle=False)
        sy=np.load(prev/'support_labels'/(old+'.npy'),allow_pickle=False)
        supp=split['support_indices']
        query=query_complement(rows,supp)
        require(len(query)==split['query_count'] and len(supp)==len(sy) and
                np.array_equal(sy,np.repeat(np.arange(6+n),5)) and len(set(rows))==len(rows)
                and rows.min()>=0 and rows.max()<len(take),'Incorrect support or query')
        np.save(dest/'stage_rows'/f'N{n:02d}.npy',rows,allow_pickle=False)
        np.save(dest/'support_labels'/(sid+'.npy'),sy,allow_pickle=False)
        write(dest/'splits'/(sid+'.json'),dict(split,split_id=sid))
    meta.update(capsule_id=capsule,split_count=len(cfg['sessions']),alignment=cfg['alignment'],
                observation_values_and_ids_reused_exactly=False)
    write(dest/'manifest.json',meta)
    report = u['pool']+'-'+rx if cfg.get('solver')=='scalr_cross_pool' else rx
    write(root/'builder_reports'/(report+'.json'),dict(capsule_id=capsule,count=len(take),scenes=counts,
          alignment=cfg['alignment'],status='VALIDATED_ONCE'))
    print('ALIGNED',rx,len(take),flush=True)
