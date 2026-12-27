"""Paired R80 generality checks from aggregate truth-last exports only.

Deletion changes reporting weights only, never prediction or competition.
No pooled-sample confidence intervals across repeated receivers or pools.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean


def read(path,name):
    with (path/'results'/f'{name}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def devices(path,method,stage):
    groups={}
    for row in read(path,'devices'):
        if row['arm']==method and int(row['n'])==stage:
            unit=row['seed'],row['pool'],row['episode'],row['rx']
            values=groups.setdefault(unit,{})
            if row['tx'] in values:
                raise ValueError('Duplicate device')
            values[row['tx']]=(int(row['count']),float(row['recall']))
    return groups


def linked(report,reference,method,stage,primary):
    a=devices(report,primary,stage)
    b=devices(reference,method,stage)
    origin=devices(report,primary,0)
    if not a or a.keys()!=b.keys() or a.keys()!=origin.keys():
        raise ValueError('Receiver or source seed mismatch')
    old=set(next(iter(origin.values())))
    all_tx=set(next(iter(a.values())))
    for unit,values in a.items():
        if set(values)!=all_tx or set(b[unit])!=all_tx or set(origin[unit])!=old:
            raise ValueError('Mismatched identity roles')
        if any(values[t][0]!=b[unit][t][0] for t in all_tx):
            raise ValueError('Mismatched physical counts')
    if len(old)!=6 or len(all_tx)!=6+stage or not old<all_tx:
        raise ValueError('Incorrect stage')
    return a,b,old,all_tx-old


def summary(report,reference,method,stage,primary='accord'):
    a,b,old,new=linked(report,reference,method,stage,primary)
    def get(data,rx=None,omit=None):
        selected=[v for u,v in data.items() if u[-1]!=rx]
        vals=[]
        for unit in selected:
            x,y=(mean(unit[t][1] for t in cohort-{omit}) for cohort in (old,new))
            vals.append((x,y,2*x*y/max(x+y,1e-12)))
        return list(map(mean,zip(*vals)))
    rx_set={u[-1] for u in a}
    for kind,values in [('all',['all']),('omit_old',sorted(old)),('omit_new',sorted(new)),
                        ('omit_rx',sorted(rx_set) if len(rx_set)>1 else [])]:
        for value in values:
            options={'rx':value} if kind=='omit_rx' else {'omit':value} if kind!='all' else {}
            one,two=get(a,**options),get(b,**options)
            yield dict(run=report.name,reference=reference.name,method=method,n=stage,
                       contrast=kind,removed=value,units=sum(u[-1]!=options.get('rx') for u in a),
                       **{key:x-y for key,x,y in zip(('old','new','H'),one,two,strict=True)})


def collect(reports,renew=None,primary='accord'):
    for report in reports:
        refs=[(report,'rephase'),(report,'concord')]
        if primary=='neighbor':
            refs.extend(((report,'accord'),(report,'reconcile'),(report,'align')))
        elif primary in ('contrast','align'):
            refs.extend(((report,'accord'),(report,'reconcile')))
        elif primary=='reconcile':
            refs.append((report,'accord'))
        elif report.name.endswith('-r80'):
            if renew is None:
                raise ValueError('R80 needs the matched R78 report')
            refs.append((renew,'renew'))
        for ref,key in refs:
            for stage in (5,10,20):
                results=list(summary(report,ref,key,stage,primary))
                def fixed(path,name):
                    row,=(r for r in read(path,'summary') if r['arm']==name and int(r['n'])==stage)
                    return row
                current,base=fixed(report,primary),fixed(ref,key)
                for k in ('old','new','H'):
                    if abs(results[0][k]-(float(current[k])-float(base[k])))>1e-7:
                        raise ValueError('Paired macro-averages disagree')
                yield from results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports',type=Path,nargs='+')
    p.add_argument('--renew',type=Path)
    p.add_argument('--primary',choices=('accord','reconcile','contrast','align','neighbor'),default='accord')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    rows=list(collect(args.reports,args.renew,args.primary))
    with args.output.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
