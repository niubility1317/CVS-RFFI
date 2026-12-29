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


ROSTER_ANCHORS = {
    'roster_selective':'route_selective', 'roster_strict':'route_strict',
    'roster_agreement':'route_agreement', 'roster_prefix':'route_selective',
    'roster_latest':'route_selective', 'roster_inside':'route_selective',
    'roster_raw':'raw', 'roster_raw_direct':'raw', 'roster_raw_paired':'raw',
}


def roster_scores(named,table,routes):
    """Use verifier evidence only to choose among current-packet nominations."""
    row=np.arange(len(table))
    raw=named['raw']
    initial=routes['route_agreement'][0]
    p,d=named['prefix_evidence'],named['pe_direct']
    last,control=named['originals'],named['orig_direct']
    def best(incumbent,*nominations):
        # A tie always favors the incumbent. No candidate may reopen a rejection.
        who=incumbent.copy()
        for j in nominations:
            use=table[row,j]>table[row,who]
            who[use]=j[use]
        return who
    winner=best(initial,last,control,p,d)
    internal=np.where((initial<6)&(last<6),last,initial)
    names=dict(roster_selective=winner,roster_strict=winner,roster_agreement=winner,
               roster_prefix=best(initial,p,d),roster_latest=best(initial,last,control),
               roster_inside=best(initial,internal),roster_raw=best(raw,last,control,p,d),
               roster_raw_direct=best(raw,control,d),roster_raw_paired=best(raw,last,p))
    return {k:(names[k],table[row,raw] if base=='raw' else routes[base][1])
            for k,base in ROSTER_ANCHORS.items()}


def packet_inputs(decision,verified,classes,split_id):
    names=tuple(classes)
    values=np.asarray(verified,dtype=float)
    if (not names or names!=tuple(decision['classes']) or len(set(names))!=len(names)
            or values.shape!=(len(names),) or not np.isfinite(values).all()
            or not decision['coordinate_version'].startswith('aligned/S0Q0/'+split_id+'/')
            or not decision['coordinate_version'].endswith('/originals117')):
        raise ValueError('Incompatible roster, policy, or verifier')
    def best(key):
        v=np.asarray(decision[key])
        if v.shape!=values.shape or not np.isfinite(v).all():
            raise ValueError('Bad candidate table')
        return np.asarray([min(range(len(v)),key=lambda i:(-v[i],names[i]))])
    source=dict(originals='scores',orig_direct='direct',prefix_evidence='prefix_scores',
                pe_direct='prefix_direct',guarded='guarded_scores',raw='raw')
    named={k:best(v) for k,v in source.items()}
    table=values[None]
    routes=route_scores(named['prefix_evidence'],named['pe_direct'],named['guarded'],named['raw'],table)
    return names,table,named,routes


def roster_handoff(decision,verified,*,classes,split_id,policy='roster_selective'):
    """Frozen membership from R116 or R88 and per-name verification for R117."""
    if policy not in ROSTER_ANCHORS:
        raise ValueError('Unknown roster handoff')
    names,table,named,routes=packet_inputs(decision,verified,classes,split_id)
    values=table[0]
    who,member=roster_scores(named,table,routes)[policy]
    anchor=ROSTER_ANCHORS[policy]
    ref=int(named['raw'][0] if anchor=='raw' else routes[anchor][0][0])
    i=int(who[0])
    return dict(identity=names[i] if member[0]>=0 else None,accepted=bool(member[0]>=0),
                candidate=names[i],membership_score=float(member[0]),identity_score=float(values[i]),
                reference=names[ref],policy=policy,member_policy=anchor,
                switched=bool(member[0]>=0 and i!=ref))


CONDITIONAL = {
    'hold_consensus':('raw','route_agreement'), 'hold_latest':('raw','latest_agreement'),
    'hold_paired':('raw','originals'), 'hold_direct':('raw','orig_direct'),
    'hold_selective':('route_selective','latest_agreement'),
}
LATEST_ROUTES=('latest_agreement','latest_selective','latest_strict')


def verified_routes(named, table, routes):
    """Retain the anchor's acceptance score. Recompute the switch at each operating point."""
    row=np.arange(len(table))
    latest=route_scores(named['originals'],named['orig_direct'],named['guarded'],named['raw'],table)
    out={key:latest[key.replace('latest_','route_')] for key in LATEST_ROUTES}
    source={k:(named[k],table[row,named[k]]) for k in ('raw','originals','orig_direct')}
    source.update(routes)
    source.update(out)
    for policy,(anchor,proposal) in CONDITIONAL.items():
        base,s=source[anchor]
        new,t=source[proposal]
        pick=np.where((s>=0)&(t>=0),new,base)
        out[policy]=(pick,s)
    return out


def confirmed_handoff(decision,verified,*,classes,split_id,policy='hold_consensus'):
    """At threshold zero, a proposal replaces an accepted name if it too is verified."""
    names,table,named,routes=packet_inputs(decision,verified,classes,split_id)
    if policy not in CONDITIONAL:
        raise ValueError('Expected a membership-preserving policy')
    options=verified_routes(named,table,routes)
    result,score=options[policy]
    anchor,proposer=CONDITIONAL[policy]
    i=int(result[0])
    j=int(named['raw'][0] if anchor=='raw' else routes[anchor][0][0])
    proposal=int(named[proposer][0] if proposer in named else
                 (options if proposer in options else routes)[proposer][0][0])
    return dict(accepted=bool(score[0]>=0),identity=names[i] if score[0]>=0 else None,
                candidate=names[i],reference=names[j],proposed=names[proposal],policy=policy,
                member_policy=anchor,membership_score=float(score[0]),identity_score=float(table[0,i]),
                switched=bool(score[0]>=0 and j!=i))
