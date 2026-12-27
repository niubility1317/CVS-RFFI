"""Post-score ordering changes for the same physical pairs; no new decision or threshold."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def compare(v,a,b):
    return (np.sign(v[a]-v[b])+1.)/2.


def changes(old,new):
    return float(np.maximum(old-new,0).sum()),float(np.maximum(new-old,0).sum())


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    roster=np.array(truth['roster'])
    days=np.array([v['day'] for v in truth['queries']])
    rows=[]
    for n in cfg['stages']:
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(np.array_equal(ids,head['ids']) and np.array_equal(roster[:n],head['names']),'Head mismatch')
            pred=head['y']
        good=np.flatnonzero(y==pred)
        unk=np.flatnonzero(y>=n)
        a,b=np.nonzero(pred[good,None]==pred[None,unk])
        a,b=good[a],unk[b]
        for number in (76,85,86):
            root=runs/f'20261226-phase2-osr-continual-wisig-s2026092701-r{number}'
            st=read(root/'summary/status.json')
            require(st['complete'] and st['classifier_ref']==cfg['classifier_ref'],'Unscored parent')
            with np.load(root/'osr'/f'pred-{n}.npz') as f:
                require(np.array_equal(ids,f['ids']) and np.array_equal(roster[:n],f['names']),'Order mismatch')
                z=f['predictive']
                s=f['score']
                arms=f['arms'].tolist()
            for j in ([7] if number==76 else [5,6,7]):
                v=z.mean(1) if j==7 else z[:,j-5]
                direct=v[np.arange(len(ids)),pred]
                peak=v.max(1)
                align=v.argmax(1)==pred
                shifts=s[:,j]-s[:,4]
                # The old correction is the only selection transform used in the last step.
                for day in ['all',*np.unique(days)]:
                    selected=(days[a]==day)&(days[b]==day) if day!='all' else np.ones(len(a),bool)
                    groups={'all':selected}
                    if n==26:
                        for u,c in sorted(set(zip(y[b],pred[b]))):
                            groups[roster[u]+'/'+roster[c]]=selected&(y[b]==u)&(pred[b]==c)
                    for name,mask in groups.items():
                        if not mask.any():
                            continue
                        i,k=a[mask],b[mask]
                        direct_win,peak_win,shift_win,base_win,final_win=[compare(t,i,k) for t in
                            (direct,peak,shifts,s[:,4],s[:,j])]
                        lose1,gain1=changes(direct_win,peak_win)
                        lose2,gain2=changes(shift_win,final_win)
                        rescued,damaged=changes(base_win,final_win)[::-1]
                        rows.append(dict(version=number,n=n,arm=arms[j],day=day,group=name,pairs=len(i),
                              direct=float(direct_win.mean()),peak=float(peak_win.mean()),shift=float(shift_win.mean()),
                              base=float(base_win.mean()),final=float(final_win.mean()),
                              known_match=float(align[i].mean()),unknown_match=float(align[k].mean()),
                              peak_loss=lose1,peak_gain=gain1,add_loss=lose2,add_gain=gain2,
                              baseline_rescued=rescued,baseline_damaged=damaged))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
