"""Offline, one-time development capsule construction. Never imported by inference."""
from pathlib import Path
import pickle
import zipfile

import numpy as np

from experiments.pamf_phase2_practical.data import observe
from experiments.pamf_phase2_practical.features import fft96
from experiments.pamf_phase2_practical.full_data import full_members, legacy_reference, rows
from experiments.pamf_phase2_practical.io import read, require, write


def eligible(x, previous):
    v = rows(x)
    legacy = previous if previous is not None else v[:0]
    require(np.isin(legacy, v).all(), 'Compact/Full receiver, date or device mismatch')
    _, unique = np.unique(v, return_index=True)
    return np.sort(unique[~np.isin(v[unique], legacy)])


def read_member(pair):
    path, member = pair
    with zipfile.ZipFile(path) as z, z.open(member) as f:
        return pickle.load(f)


def build(project, root, cfg, plan):
    rx, ref = cfg['receiver'], plan['neighbor_receiver']
    old, additions, fixed = (plan[k] for k in ('old', 'arrival', 'permanent'))
    roster = old + additions + fixed
    reserved = {'1-19','18-2','19-2','2-19','3-19','1-1','14-7','2-1','20-1',
                '7-14','7-7','8-8','24-1','24-18','3-2'}
    require(rx != ref and not {rx, ref} & reserved and len(set(roster)) == len(roster)
            and not set(roster) & set(plan['excluded']) and len(old)==6
            and len(old+additions)==cfg['stages'][-1] and len(fixed)>0, 'Role collision')
    sup, days = plan['support_day'], plan['query_days']
    require(len(set([sup]+days))==len(days)+1, 'Support and query dates overlap')
    private, public = root/'private', root/'capsule'
    private.mkdir()
    public.mkdir()
    full = project/'data/raw_full_wisig_eq_20261029'
    members = full_members(full, [sup]+days, [rx])
    members.update(full_members(full, [sup], [ref]))
    legacy, _ = legacy_reference(project/'Dataset_WigSig', roster, [rx,ref])
    mix = read('configs/pamf_phase2_practical_mixture_20261028.json')
    mix['receiver_seed'] = plan['receiver_seed']
    pool = {k:plan[k] for k in ('channel_seed','scene_seed')}
    rng = np.random.default_rng(plan['sample_seed'])
    opaque = np.random.default_rng(plan['opaque_seed'])
    mapping, seen, calibration, supports, query = [], set(), [], [], []
    for r, day in [(ref,sup),(rx,sup)]+[(rx,d) for d in days]:
        data = read_member(members[r,day])
        reference = r == ref
        for c, tx in enumerate(roster):
            if not reference and day==sup and c>=len(old+additions):
                continue
            x = data['data'][data['node_list'].index(tx)]
            indices = eligible(x, legacy.get((r,tx,day)))
            k = plan['reference_k'] if reference else (cfg['shots'] if day==sup else plan['per_day'])
            require(len(indices)>=k, f'Insufficient unused rows {r}/{tx}/{day}: {len(indices)}')
            chosen = rng.choice(indices,k,replace=False)
            if reference:
                # Independent clean reference, used only for a score-side similarity stratum.
                profile = fft96(x[chosen].transpose(0,2,1)).mean(0)
                calibration.append(profile / np.linalg.norm(profile))
            for i in chosen:
                key = (r, tx, day, 1, int(i))
                require(key not in seen, 'Repeated physical record')
                seen.add(key)
                if reference:
                    mapping.append(dict(key=key, role='neighbor_reference'))
                    continue
                identifier = opaque.bytes(16).hex()
                iq, meta = observe(x[i].T, mix['scenarios'], sid=identifier,
                                   session=f'rx:{r}/day:{day}', pool=pool, mixture=mix)
                require(iq.shape==(2,256) and np.isfinite(iq).all(), 'Invalid received IQ')
                entry = dict(key=key, opaque_id=identifier, y=c, day=day, **meta)
                if day==sup:
                    supports.append((identifier,iq,c))
                    mapping.append(dict(entry,role='support'))
                else:
                    query.append((identifier,iq,c,day,meta['scenario']))
                    mapping.append(dict(entry,role='query'))
        del data
        print('BUILT',r,day,len(seen),flush=True)
    ids = [v[0] for v in supports+query]
    require(len(ids)==len(set(ids)), 'Opaque ID collision')
    opaque.shuffle(query)
    np.savez(public/'query.npz', ids=[v[0] for v in query], iq=np.stack([v[1] for v in query]))
    # All roster metadata and the similarity audit stay private.
    a = np.asarray(calibration)
    require(np.isfinite(a).all(), 'Invalid reference profiles')
    near = {}
    for n in cfg['stages']:
        proximity = (a[n:] @ a[:n].T).max(axis=1)
        near[str(n)] = (n+np.argsort(-proximity,kind='stable')[:int(np.ceil(len(proximity)/4))]).tolist()
    write(private/'mapping.json', mapping)
    write(private/'truth.json', dict(roster=roster, near=near,
          queries=[dict(id=v[0],y=v[2],day=v[3],scene=v[4]) for v in query]))
    previous = 0
    for n, sid in zip(cfg['stages'], cfg['splits'], strict=True):
        batch = supports[previous*cfg['shots']:n*cfg['shots']]
        require([v[2] for v in batch]==np.repeat(np.arange(previous,n),cfg['shots']).tolist(),
                'Incorrect physical support prefix')
        np.savez(public/(sid+'.npz'), ids=[v[0] for v in batch], iq=np.stack([v[1] for v in batch]),
                 y=[v[2] for v in batch], names=roster[previous:n], split_id=sid,
                 capsule_id=cfg['capsule'])
        previous = n
    write(public/'manifest.json',dict(protocol_schema='p2_min_v1', phase2_data_status='VALIDATED_ONCE',
          capsule_id=cfg['capsule'],split_ids=cfg['splits'],receiver=rx,k=cfg['shots'],
          single_leo_observation=True,clean_source_runtime_access=False,query_fit_access=False,
          query_decision_policy='per_sample_all_registered_classes'))
    write(root/'built.json',dict(unique_physical=len(seen),support=len(supports),query=len(query),
          reference=len(roster)*plan['reference_k'],compact_excluded=True,overlap=0,receiver=rx,
          dates=days,neighborhood='Independent RX24-12 clean 5-record FFT96 centroid, nearest quartile'))
    print('VALIDATED_ONCE',cfg['capsule'],len(query),flush=True)


if __name__=='__main__':
    project = Path.cwd().parents[1]
    cfg = read('configs/osr_r01.json')
    build(project, project/'runs'/cfg['run_id'], cfg, read('configs/osr_r01_builder.json'))
