"""Read-only retrospective of fixed R17B cells and device-deletion sensitivity."""
import csv
from pathlib import Path
import sys
import numpy as np


def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def h(a,r):
    return 2*a*r/(a+r) if a+r else 0.


def main(out):
    end=int(out.parent.name[-2:])
    results=[]
    device={}
    for j in range(21,end+1):
        root=out.parents[1]/(out.parent.name[:-2]+str(j))/'results'
        metrics=read(root/'metrics.csv')
        devices=read(root/'devices.csv')
        for path in ['raw','dura']:
            cells=[r for r in metrics if r['n']=='26' and r['path']==path and r['subset']=='all']
            assert len(cells)==8
            for r in cells:
                arm=r['arm']
                rows=[v for v in devices if v['n']=='26' and v['arm']==arm and v['path']==path]
                assert len(rows)==36 and all(v['count']=='48' for v in rows)
                a={v['tx']:float(v['A']) for v in rows if v['A']}
                b={v['tx']:float(v['R']) for v in rows if v['R']}
                assert len(a)==26 and len(b)==10 and set(a).isdisjoint(b)
                avg=lambda z:sum(z.values())/len(z)
                assert abs(h(avg(a),avg(b))-float(r['H']))<1e-10
                def leave(tx):
                    left={k:v for k,v in a.items() if k!=tx}
                    right={k:v for k,v in b.items() if k!=tx}
                    return h(avg(left),avg(right))
                device[path,j,arm]=({k:leave(k) for k in a},{k:leave(k) for k in b})
                record=dict(path=path,run=j,arm=arm)
                record.update({k:float(r[k]) for k in ('B','C','A','W','loss','R','H','auc','upper_R')})
                record['known_pass']=int(record['C']>=.9-1e-12 and record['loss']<=.02+1e-12)
                results.append(record)
    with (out/'r17_archive.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    with (out/'h_deletion.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['path','arm','prior_run','prior_arm','change','drop_known_min','drop_known_max',
                         'drop_unknown_min','drop_unknown_max','positive','zero','negative'])
        for path in ('raw','dura'):
            group=[r for r in results if r['path']==path]
            for k in ('auc','H','upper_R'):
                v=max(group,key=lambda r:r[k])
                print(path,k,v['run'],v['arm'],v[k])
            old=max((r for r in group if r['run']<end),key=lambda r:r['H'])
            qualified=[r for r in group if r['known_pass']]
            print('known pass',len(qualified),'best R',max(r['R'] for r in qualified),
                  'AUC >= .81',sum(r['auc']>=.81 for r in group))
            for name in ('residual_top','residual_mix'):
                target=next(r for r in group if r['run']==end and r['arm']==name)
                refs=[old]+[v for v in group if v['run']==end and v['arm'] in ('pa_event','residual_top') and v!=target]
                for ref in refs:
                    a=device[path,end,name]
                    b=device[path,ref['run'],ref['arm']]
                    assert all(x.keys()==y.keys() for x,y in zip(a,b))
                    known,unknown=[np.array([x[k]-y[k] for k in x]) for x,y in zip(a,b)]
                    d=np.r_[known,unknown]
                    row=[path,name,ref['run'],ref['arm'],target['H']-ref['H'],
                         known.min(),known.max(),unknown.min(),unknown.max(),
                         (d>1e-12).sum(),(abs(d)<=1e-12).sum(),(d< -1e-12).sum()]
                    writer.writerow(row)
                    if path=='dura':print(row)


if __name__=='__main__':
    main(Path(sys.argv[1]))
