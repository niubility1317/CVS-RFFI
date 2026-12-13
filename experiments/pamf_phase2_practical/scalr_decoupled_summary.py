"""Offline R10-R17 tables from the aggregate gzip emitted by scalr_stability_readout."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
import sys


COUNTS = ('corrected','lost','net','changed','group_switched','old_corrected','old_lost',
          'new_corrected','new_lost','displaced_before','displaced_after','recovered',
          'evicted','old_rank_changes')
METRICS = ('old','new','H','F1','floor','restricted','past_new','added','old_to_new',
           'new_to_old','B_to_C_loss','internal_loss','displacement')


def base(arm):
    if arm=='R42':
        return arm
    # P is fitted at registration. B_R is its starting point.
    return 'B_W' if len(arm)==3 and arm[1]=='W' else 'B_R'


def aggregate(raw):
    cells, detail, cost, cal, switches = [], [], [], [], []
    for unit,item in raw.items():
        pool,rx = unit.split('-',1)
        by = {(r['n'],r['arm']):r for r in item['rows']}
        counter = (20,'guard') in by
        gain_pilot = (20,'r11') in by
        expected = (71 if (20,'smooth_dual') in by else
                    53 if (20,'no_valid') in by else 47 if (20,'conditional_cohort') in by else
                    66 if (20,'pair_auto') in by else 65 if (20,'r13') in by else 59 if (20,'r12') in by
                    else 53 if gain_pilot else 47 if counter else 66)
        if len(by)!=expected or len(item['rows'])!=expected:
            raise ValueError('Incomplete pilot or reference results')
        for (n,arm),row in by.items():
            r = dict(row)
            axes = r.pop('detail')
            r.update(B_to_C_loss=None,internal_loss=None,displacement=None)
            if n:
                old = by[0,base(arm)]['old']
                r.update(B_to_C_loss=old-r['old'],internal_loss=old-r['restricted'],
                         displacement=r['restricted']-r['old'])
            cells.append(r)
            for axis,groups in axes.items():
                for label,(count,value) in groups.items():
                    detail.append(dict(pool=pool,rx=rx,k=5,n=n,arm=arm,axis=axis,group=label,
                                       count=count,recall_or_macro=value))
        for s in item['changes']:
            n = s['n']
            a,b = by[n,s['control']],by[n,s['arm']]
            net = s['corrected']-s['lost']
            if net!=b['correct']-a['correct'] or net!=s['old_corrected']+s['new_corrected']-s['old_lost']-s['new_lost']:
                raise ValueError('Paired net disagrees with independent scores')
            metric = 'H' if n else 'old'
            switches.append(dict(s,net=net,delta_pp=100*(b[metric]-a[metric])))
        for z in item['fits']:
            a = z['reference']
            n = z['n']
            cost.append(dict(pool=pool,rx=rx,k=5,n=n,added=z['added'],physical_rows=z['physical_rows'],
                             extract_s=z['feature_seconds'],fit_s=z['fit_seconds'],bytes=z['state_bytes']))
            if n:
                d = {k:a[k] for k in ('old_weight','new_weight','old_agreement','new_agreement')}
                for variant in ('protected','uniform'):
                    d.update({variant+'_'+k:v for k,v in a[variant].items()})
                if counter:
                    d.update({k:a[k] for k in ('local_scale','allocation','held_old','held_new',
                                                'local_old','local_new','shared_vote_new')})
                    d.update({'cap_'+k:v for k,v in a['cap'].items()})
                    for variant,params in a['steps'].items():
                        d.update({variant+'_'+k:v for k,v in params.items()})
                    if gain_pilot:
                        d.update(a['gain'])
                        d.update(a.get('persistence',{}))
                        d.update(a.get('actions',{}))
                        d.update(a.get('shortlist',{}))
                d.update(a.get('risk',{}))
                d.update(a.get('dual',{}))
                cal.append(dict(pool=pool,rx=rx,k=5,n=n,**d))
    def groups(rows,keys):
        out = defaultdict(list)
        for row in rows:
            out[tuple(row[k] for k in keys)].append(row)
        for key,group in sorted(out.items()):
            if len(group)!=9 or len({(r['pool'],r['rx']) for r in group})!=9:
                raise ValueError('Incomplete paired cohort')
            yield dict(zip(keys,key)),group
    summary,effects = [],[]
    for key,rows in groups(cells,('k','n','arm')):
        s = dict(key,count=sum(r['query'] for r in rows),correct=sum(r['correct'] for r in rows))
        for m in METRICS:
            s[m] = None if rows[0][m] is None else mean(r[m] for r in rows)
        summary.append(s)
    lookup = {(s['n'],s['arm']):s for s in summary}
    for key,rows in groups(switches,('k','n','control','arm')):
        n = key['n']
        d = [r['delta_pp'] for r in rows]
        v = dict(key,delta_pp=mean(d),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d),
                 worst_pp=min(d))
        v.update({k:sum(r[k] for r in rows) for k in COUNTS})
        if 'switch_neither' in rows[0]:
            for m in ('switch_gain','switch_harm','switch_neither','rank_gain','rank_harm'):
                v[m] = sum(r[m] for r in rows)
            if (v['group_switched']!=v['switch_gain']+v['switch_harm']+v['switch_neither']
                    or v['corrected']!=v['switch_gain']+v['rank_gain']
                    or v['lost']!=v['switch_harm']+v['rank_harm']):
                raise ValueError('Switch and rank counts do not balance')
        for axis in ('pool','rx'):
            for label in sorted({r[axis] for r in rows}):
                v[axis+'_'+label] = mean(r['delta_pp'] for r in rows if r[axis]==label)
        a,b = lookup[n,key['control']],lookup[n,key['arm']]
        for m in ('old','new','displacement','restricted','F1','old_to_new','new_to_old'):
            v[m+'_pp'] = 100*(b[m]-a[m]) if b[m] is not None else None
        effects.append(v)
    main = next(e for e in effects if (e['n'],e['control'],e['arm'])==(20,'R42','full'))
    B_pp = 100*(lookup[0,'B_R']['old']-lookup[0,'R42']['old'])
    checks = dict(H=main['delta_pp']>=1,rx=min(x for k,x in main.items() if k.startswith('rx_'))>=0,
                  recall=min(B_pp,main['old_pp'],main['new_pp'])>=-1,displacement=main['displacement_pp']<0)
    if (20,'no_valid') in lookup:
        direct = {e['n']:e for e in effects if e['control']=='parallel' and e['arm']=='full'}
        checks.update(better_H=direct[20]['delta_pp']>0,better_net=direct[20]['net']>0,
                      less_displacement=direct[20]['displacement_pp']<0,
                      early_protection=max(direct[n]['displacement_pp'] for n in (5,10))<=0,
                      new_retained=min(v['new_pp'] for v in direct.values())>=-.5,
                      fixed_winners=all(v['rank_gain']==v['rank_harm']==v['old_rank_changes']==0
                                        for v in direct.values()))
    elif (20,'conditional_cohort') in lookup:
        direct = {e['n']:e for e in effects if e['control']=='parallel' and e['arm']=='full'}
        checks.update(better_H=direct[20]['delta_pp']>0,better_net=direct[20]['net']>0,
                      less_displacement=direct[20]['displacement_pp']<0,
                      early_protection=direct[5]['displacement_pp']<=0,
                      retained=min(min(v['old_pp'],v['new_pp']) for v in direct.values())>=-1.,
                      fixed_winners=all(v['rank_gain']==v['rank_harm']==v['old_rank_changes']==0
                                        for v in direct.values()))
    elif (20,'pair_auto') in lookup:
        direct = next(e for e in effects if (e['n'],e['control'],e['arm'])==(20,'parallel','full'))
        checks.update(better_H=direct['delta_pp']>0,better_net=direct['net']>0,
                      old_retained=direct['old_pp']>=-1.,new_retained=direct['new_pp']>=-1.,
                      fixed_boundary=direct['group_switched']==0)
    elif (20,'r13') in lookup:
        def change(control):
            return next(e for e in effects if (e['n'],e['control'],e['arm'])==(20,control,'full'))
        direct = change('parallel')
        checks.update(better_H=direct['delta_pp']>0,better_net=direct['net']>0,
                      old_retained=direct['old_pp']>=-1.,new_retained=direct['new_pp']>=-1.,
                      useful_switches=change('stage_veto')['switch_gain']>change('stage_veto')['switch_harm'])
    elif (20,'r12') in lookup:
        def change(control):
            return next(e for e in effects if (e['n'],e['control'],e['arm'])==(20,control,'full'))
        direct,both = change('r12'),change('both_rank')
        checks.update(better_H=direct['delta_pp']>0,better_net=direct['net']>0,
                      old_retained=direct['old_pp']>=-1.,useful_switches=both['net']>0)
    elif (20,'r11') in lookup:
        def change(arm):
            return next(e for e in effects if (e['n'],e['control'],e['arm'])==(20,'stage_veto',arm))
        direct,proposal = change('full'),change('r11')
        checks.update(old_retained=direct['old_pp']>=-1.,useful_switches=direct['net']>0,
                      fewer_neither=direct['switch_neither']<proposal['switch_neither'],
                      better_H=direct['delta_pp']>0)
    elif (20,'guard') in lookup:
        direct = next(e for e in effects if (e['n'],e['control'],e['arm'])==(20,'guard','full'))
        checks.update(new_recovery=direct['new_pp']>0 and direct['new_to_old_pp']<0,
                      old_retained=direct['old_pp']>=-1.)
    return (dict(summary=summary,paired=cells,breakdown=detail,cost=cost,calibration=cal,
                 switches=switches,effects=effects),
            dict(primary=main,B_pp=B_pp,checks=checks,passed=all(checks.values())))


def main(source,dest):
    with gzip.open(source,'rt',encoding='utf-8') as f:
        raw = json.load(f)
    data,verdict = aggregate(raw)
    if 'retention' in next(iter(raw.values())):
        data['retention'] = [row for item in raw.values() for row in item['retention']]
    if 'coverage' in next(iter(raw.values())):
        data['coverage'] = [row for item in raw.values() for row in item['coverage']]
    if 'boundary' in next(iter(raw.values())):
        data['boundary'] = [row for item in raw.values() for row in item['boundary']]
    if 'validity' in next(iter(raw.values())):
        data['validity'] = [row for item in raw.values() for row in item['validity']]
    dest.mkdir(exist_ok=False)
    for name,rows in data.items():
        with (dest/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    text = json.dumps(verdict,indent=2,allow_nan=False)
    (dest/'verdict.json').write_text(text+'\n',encoding='utf-8')
    print(text)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
