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


def route_scores(incipient,direct,reference,raw,table):
    """Nomination uses only agreement of the matched direct and paired SCALR paths."""
    row=np.arange(len(table))
    agree=incipient==direct
    chosen=np.where(agree,incipient,reference)
    current=table[row,chosen]
    original=table[row,raw]
    loyal=table[row,reference]
    hard=np.minimum(current,original)
    fallback=np.where(current>loyal,chosen,reference)
    return dict(route_agreement=(chosen,current),
                route_strict=(chosen,hard),
                route_selective=(chosen,np.where(agree,current,hard)),
                route_held=(fallback,loyal))


def route_handoff(decision,verified,*,classes,split_id,policy='route_agreement'):
    """Deploy R116 on one R114 state and one frozen per-name verifier table."""
    names=tuple(classes)
    values=np.asarray(verified,dtype=float)
    if (not names or names!=tuple(decision['classes']) or len(set(names))!=len(names)
            or values.shape!=(len(names),) or not np.isfinite(values).all()
            or not decision['coordinate_version'].startswith('aligned/S0Q0/'+split_id+'/')
            or not decision['coordinate_version'].endswith('/prefix114')):
        raise ValueError('Incompatible registration or verifier scores')
    def best(key):
        v=np.asarray(decision[key])
        if v.shape!=values.shape or not np.isfinite(v).all():
            raise ValueError('Bad candidate table')
        return np.asarray([min(range(len(v)),key=lambda i:(-v[i],names[i]))])
    a,d,g,r=[best(k) for k in ('scores','direct','guarded_scores','raw')]
    choices=route_scores(a,d,g,r,values[None])
    if policy not in choices:
        raise ValueError('Unknown agreement policy')
    pick,member=choices[policy]
    i=int(pick[0])
    return dict(identity=names[i] if member[0]>=0 else None,accepted=bool(member[0]>=0),
                candidate=names[i],membership_score=float(member[0]),identity_score=float(values[i]),
                reference=names[g[0]],proposed=names[a[0]],direct=names[d[0]],agree=bool(a[0]==d[0]),
                policy=policy)
