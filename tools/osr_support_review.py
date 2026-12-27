"""Support-only decomposition of enrollment limits. No evaluation records."""
import csv
import sys
from pathlib import Path

import numpy as np

from experiments.osr import reciprocal_review as t


def examples(x,table,counts,cuts,params):
    """Evaluate current support probes in the retained sets for all frozen prefixes."""
    n=len(x)
    for fold in range(5):
        comp=t.w.Comparison(np.delete(x,fold,axis=1),table)
        panel=comp(x[:,fold])[1]
        ref=t.reference(comp)
        for label in range(n):
            for delete in (False,True):
                start=0
                prev=None
                for j,m in enumerate(counts):
                    omit=label if label<m else None
                    keep=~((np.arange(m)==label)&delete)
                    shift=t.base.shifts(panel[None,:m,:m],omit,delete)[1][keep]
                    h=panel[label:label+1,:m][:,keep]+shift
                    bank=ref[:m,:m][keep][:,keep]
                    bounds=params[f'limits_{m}']
                    now=t.step(h,prev,start,cuts[j,3],bank,shift,bounds)
                    if m==n:
                        z=float(t.corroboration(h,bank,shift)[0])
                        live=bool(now[0,0]>=0)
                        prev_ok=prev is not None and bool(prev[0,5]>=0)
                        top=start>0 and bool(h[0,:start].max()>=h[0,start:].max())
                        blocked=live and top and not prev_ok
                        yield dict(negative=delete,label=label,score=z,global_ok=live,prev_ok=prev_ok,
                                   top=top,eligible=blocked,high=z>=bounds[1],
                                   hit=not delete and label==h[0].argmax())
                    prev=now
                    start=h.shape[1]


def main(folder,out):
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['n','kind','total','global_pass','old_peak','prior_pass','eligible',
                     'above_high','above_high_prior','above_high_waiting','max_waiting',
                     'high','budget','genuine_top_waiting','tail_prior','tail_new','tail_global_fail',
                     'tail_waiting','first_blocked_rank'])
    for n in (6,11,16,26):
        state=t.Membership.load(folder/f'state-{n}.npz').gate
        x=state.x
        samples=list(examples(x,state.params['table'],state.counts,state.cuts,state.params))
        low,high=state.params[f'limits_{n}']
        counts=state.params[f'budget_{n}']
        pos,neg=[[a for a in samples if a['negative']==which] for which in (False,True)]
        computed,stats=t.limits(*[np.array([v['score'] for v in group]) for group in (pos,neg)])
        np.testing.assert_allclose(computed,[low,high],rtol=1e-10,atol=1e-10)
        np.testing.assert_array_equal(stats,counts)
        for name,rows in [('positive',pos),('deleted',neg)]:
            ordered=sorted(rows,key=lambda r:-r['score'])
            tail=ordered[:int(counts[0])+1]
            waiting=[r for r in rows if r['eligible']]
            strong=[r for r in rows if r['high']]
            writer.writerow((n,name,len(rows),sum(r['global_ok'] for r in rows),
                             sum(r['top'] for r in rows),sum(r['prev_ok'] for r in rows),
                             len(waiting),len(strong),sum(r['prev_ok'] for r in strong),
                             sum(r['high'] for r in waiting),max((r['score'] for r in waiting),default=''),
                             high,counts[0],sum(r['hit'] for r in waiting),
                             sum(r['prev_ok'] for r in tail),sum(not r['top'] for r in tail),
                             sum(not r['global_ok'] for r in tail),sum(r['eligible'] for r in tail),
                             next((i for i,r in enumerate(ordered,1) if r['eligible']),'')))


if __name__=='__main__':
    target=Path(sys.argv[1])
    if target.suffix=='.json':
        from experiments.pamf_phase2_practical.scalr_pilot import runtime
        cfg,_,root=runtime(str(target))
        assert cfg['verifier']=='reciprocal_review'
        target=root/'osr'
    main(target,sys.stdout)
