"""Measure within-name separation on the already scored enrollment panel."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.osr.angular_signature import evidence
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Scored records only')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    names=truth['roster']
    days=np.array([v['day'] for v in truth['queries']])
    rows=[]
    anchor=cfg['predictive_model']=='phase_anchor'
    align=cfg['predictive_model']=='support_alignment'
    six=cfg['predictive_model']=='six_response' or align
    patch=cfg['predictive_model']=='local_activation' or anchor or six
    named=cfg.get('named_verification',False)
    compare=cfg['predictive_model']=='candidate_strength' or patch or named
    profiles=runs/'20261226-phase2-osr-continual-wisig-s2026092701-r83' if compare else root
    for n in cfg['stages']:
        with np.load(profiles/'osr'/f'pred-{n}.npz') as f, \
             np.load(profiles/'osr'/f'state-{n}.npz') as state, \
             np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r76'/'osr'/f'pred-{n}.npz') as earlier, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(h['ids'],ids) and h['names'].tolist()==names[:n]
                        for h in (f,earlier,head)),'Mismatched scores')
            pred=head['y']
            select=(np.arange(len(y)),pred)
            angles=evidence(f['predictive'],state[f'sig_model_{n}'])
            s=f['score']
            require(np.array_equal(s[:,4]>=0,earlier['score'][:,4]>=0),'Wrong baseline')
            values={'r67':s[:,4],'r76':earlier['score'][:,7],'r82':s[:,5],'r83':s[:,7],
                    'identity':f['evidence'][:,n:2*n][select],
                    'time':f['witness'][:,0][select],'pa':f['witness'][:,1][select],
                    'cross':f['witness'][:,2][select],
                    'band':earlier['predictive'][:,0][select],'pamf':earlier['predictive'][:,1][select],
                    'angle':angles[:,0][select],'signature':angles[:,2][select]}
        if compare:
            with np.load(root/'osr'/f'pred-{n}.npz') as now:
                require(np.array_equal(now['ids'],ids) and now['names'].tolist()==names[:n]
                        and np.array_equal(values['r67']>=0,now['score'][:,4]>=0),'Unmatched candidate trial')
                s=now['score']
                if named:
                    for j,label in enumerate(now['arms'].tolist()[5:],5):
                        values['trial_'+label]=s[:,j]
                elif patch:
                    z=now['predictive']
                    if align:
                        with np.load(root/'osr'/f'state-{n}.npz') as state:
                            w=state[f'align_{n}']
                        current=np.einsum('jk,ikt->ijt',w,z)
                        values.update(equal=z.mean(1)[select],direct=current[:,0][select],joint=current[:,1][select],
                                      equal_gate=s[:,5],direct_gate=s[:,6],joint_gate=s[:,7])
                    elif six:
                        values.update(six_direct=z.mean(1)[select],six_free_peak=z.max(2).mean(1),
                                      six_linked_peak=z.mean(1).max(1),free_gate=s[:,6],linked_gate=s[:,7])
                    elif anchor:
                        values.update(magnitude=z[:,0][select],complex_response=z[:,1][select],
                                      joint=z.mean(1)[select],magnitude_gate=s[:,5],complex_gate=s[:,6],
                                      paired_gate=s[:,7])
                    else:
                        values.update(repeat=z[:,0][select],tail=z[:,1][select],joint=z.mean(1)[select],
                                      repeat_gate=s[:,5],tail_gate=s[:,6],paired_gate=s[:,7])
                else:
                    require(np.allclose(values['r76'],s[:,5]),'Changed R76')
                    values.update(hard=s[:,6],soft=s[:,7])
        for day in ['all',*np.unique(days)]:
            sel=days==day if day!='all' else np.ones(len(y),bool)
            for u in range(n,len(names)):
                target=sel&(y==u)
                for c in np.unique(pred[target]):
                    k=sel&(y==c)&(pred==c)
                    m=target&(pred==c)
                    row=dict(n=n,day=day,unknown=names[u],claimed=names[c],count=int(m.sum()),known=int(k.sum()),
                             pairs=int(m.sum()*k.sum()),allowed=int((m&(s[:,7]>=0)).sum()),
                             kept=int((k&(s[:,7]>=0)).sum()))
                    for label,v in values.items():
                        diff=v[k,None]-v[m][None]
                        row[label]=float((diff>0).mean()+.5*(diff==0).mean()) if diff.size else None
                    rows.append(row)
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
