"""Source-only R90/R91 ranking. Each input row describes a source V condition."""
from statistics import mean
from math import isfinite


def _compare(primary,styles,masked,control):
    """In-place annotation, in preregistered order. Scores are percentage points."""
    names=[r['model'] for r in primary]
    if (names[:2]!=['E50',control] or len(set(names))!=len(names)
            or not all(r['readout']=='native' for r in primary) or len(names)<3):
        raise ValueError('Unexpected source readers')
    obs={r['version'].removesuffix('_e75'):r for r in masked}
    if (len(obs)!=len(masked) or set(obs)!=set(names[1:]) or
            any(r['scene']!='six' or r['readout']!='native' for r in masked)):
        raise ValueError('Expected one six-scene native masked-pair score per E75 reader')
    for row in primary:
        name=row['model']
        paired=[s for s in styles if s['model']==name and s['reference']=='mixed_support'
                and s['readout']=='native' and s['style'] in ('oneTap','independentSpread')]
        if len(paired)!=2 or len({s['style'] for s in paired})!=2:
            raise ValueError('Expected both unseen source generator styles')
        row['mixed_H']=mean(float(z['six_H']) for z in paired)
        row['selection']=(2*row['six_H']+row['six_auc']+row['six_oscr']+row['H']+row['joint'])/6
        row['eligible']=False
        if name!='E50':
            row['masked_A']=float(obs[name]['A'])
            row['masked_R']=float(obs[name]['R'])
        else:
            row['masked_A']=row['masked_R']=None
        if any(not isfinite(row[k]) or not 0.<=row[k]<=100. for k in
               ('six_A','six_R','six_H','six_auc','six_oscr','H','joint','old_loss','post_loss',
                'mixed_H','selection')+(('masked_A','masked_R') if name!='E50' else ())):
            raise ValueError('Expected finite source percentages')
    ref=primary[1]
    for r in primary:
        r['held_A_R']=min(r[k]-ref[k] for k in ('six_A','six_R'))>=-1
        r['registration_kept']=max(r[k]-ref[k] for k in ('old_loss','post_loss'))<=1
        r['gain']=max(r[k]-ref[k] for k in ('six_H','six_auc'))>=.5
        r['mixed_kept']=r['mixed_H']>=ref['mixed_H']
        r['masked_kept']=r['model']!='E50' and min(r[k]-ref[k] for k in ('masked_A','masked_R'))>=-1
        r['eligible']=r['model'] not in names[:2] and r['held_A_R'] and r['registration_kept'] and (
            r['gain'] and r['mixed_kept'] and r['masked_kept'] and r['selection']>ref['selection'])


def select(primary,styles,masked):
    _compare(primary,styles,masked,'joint54')
    qualified=[r for r in primary[2:] if r['eligible']]
    name=max(qualified or primary[2:],key=lambda x:x['selection'])['model']
    for r in primary:
        r['selected']=r['model']==name
    return name


def select_geometry(primary,styles,masked,thresholds):
    """Keep the R91 membership gates and independently check source angular drift."""
    names=[r['model'] for r in primary]
    if set(thresholds)!=set(names) or names[:2]!=['E50','sOnly']:
        raise ValueError('Expected matched L thresholds and sOnly reference')
    den=abs(thresholds['sOnly']-thresholds['E50'])
    if den<1e-8 or not all(isfinite(z) and -1.<=z<=1. for z in thresholds.values()):
        raise ValueError('Degenerate source reference distance')
    _compare(primary,styles,masked,'sOnly')
    for r in primary:
        r['native_tau']=thresholds[r['model']]
        r['D']=abs(r['native_tau']-thresholds['E50'])/den
        r['geometry_kept']=r['D']<=.75
        r['membership_kept']=r['eligible']
        r['eligible']=r['membership_kept'] and r['geometry_kept']
    new=primary[2:]
    passed=[r for r in new if r['eligible']]
    closer=[r for r in new if r['geometry_kept']]
    chosen=(max(passed or closer,key=lambda x:x['selection']) if closer
            else min(new,key=lambda x:x['D']))
    for r in primary:
        r['selected']=r is chosen
    return chosen['model']
