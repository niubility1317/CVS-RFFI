"""Paired SCALR name handoff against the same frozen per-name OSR verifier."""
import numpy as np


def choose(guarded,background,physical,joint,table,*,mode='either'):
    """Keep exactly the same acceptance set for every possible threshold on the incumbent."""
    if mode not in ('either','both','score'):
        raise ValueError('Unknown witness rule')
    batch=len(guarded)
    if (guarded.shape!=background.shape or guarded.shape!=(batch,) or table.ndim!=2
            or table.shape!=physical.shape or table.shape!=joint.shape or len(table)!=batch
            or not all(np.isfinite(x).all() for x in (physical,joint,table))
            or not all(np.issubdtype(x.dtype,np.integer) and np.all((x>=0)&(x<table.shape[1]))
                       for x in (guarded,background))):
        raise ValueError('Incorrect packet, name or witness dimensions')
    i=np.arange(batch)
    base,alternative=table[i,guarded],table[i,background]
    a,b=physical.argmax(1)==background,joint.argmax(1)==background
    evidence={'either':a|b,'both':a&b,'score':np.ones(batch,bool)}[mode]
    winner=np.where((alternative>base)&evidence,background,guarded)
    return winner,base


def handoff(decision,verified,*,classes,split_id,mode='either'):
    """One R109 decision and externally computed frozen verifier scores, no stream state."""
    names=tuple(classes)
    z=np.asarray(verified,dtype=float)
    if (names!=tuple(decision['classes']) or not names or z.shape!=(len(names),)
            or not decision['coordinate_version'].startswith('aligned/S0Q0/'+split_id+'/')
            or not decision['coordinate_version'].endswith('/background109')):
        raise ValueError('Incompatible frozen roster')
    def best(x):
        v=np.asarray(x)
        if v.shape!=z.shape or not np.isfinite(v).all():
            raise ValueError('Incorrect SCALR output')
        return np.asarray([min(range(len(names)),key=lambda j:(-v[j],names[j]))])
    prior,new=best(decision['guarded_scores']),best(decision['scores'])
    pick,g=choose(prior,new,np.asarray(decision['subband_z'])[None],
                  np.asarray(decision['paired_z'])[None],z[None],mode=mode)
    j=int(pick[0])
    return dict(identity=names[j] if g[0]>=0 else None,accepted=bool(g[0]>=0),
                reference=names[prior[0]],proposed=names[new[0]],candidate=names[j],
                membership_score=float(g[0]),identity_score=float(z[j]),
                switched=bool(g[0]>=0 and j!=prior[0]))
