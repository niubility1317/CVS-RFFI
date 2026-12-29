"""Aggregate paired SCALR budget results. The dashboard reads no packet records."""
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


NAMES = dict(raw='R88 直通', pagr='仅恢复 PAMF', mean='两路等权', block_direct='分块直通',
             blocks='分块双路', initial='仅原六类估计末级域统计', pooled_direct='同法直通',
             pooled='联合支持库双路', R42='R42', R13='R13')
K = (1,5,10,20)
STAGES = (6,8,11,16,26)


def read(path,table):
    def convert(k,v):
        if k in ('arm','pool','episode','rx','panel','group','sid','band'):
            return v
        return float(v) if v else None
    with (path/'results'/(table+'.csv')).open(encoding='utf-8-sig') as f:
        return [{k:convert(k,v) for k,v in row.items()} for row in csv.DictReader(f)]


def save(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def audit(path):
    status=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))
    units,summary,retained,costs,pairs=[read(path,k) for k in ('units','summary','retained','costs','pairs')]
    count=status['panels']
    if count not in (2,10) or status['status']!='SCORED' or status['candidate']!='pooled' or status['gate']!='disabled':
        raise ValueError('Incomplete or wrong panel')
    if len(units)!=2*185*count or len(summary)!=370 or len(costs)!=20*count:
        raise ValueError('Unexpected stage count')
    index={(r['panel'],r['pool'],r['rx'],r['k'],r['classes'],r['arm']):r for r in units}
    panels=sorted({(r['pool'],r['rx']) for r in units})
    if len(panels)!=count or len(index)!=len(units):
        raise ValueError('Incomplete receiver grid')
    for r in summary:
        rows=[index[r['panel'],pool,rx,r['k'],r['classes'],r['arm']] for pool,rx in panels]
        if any(sum(x[z] for x in rows)!=r[z] for z in ('count','correct')):
            raise ValueError('Incorrect physical counts')
        if any(abs(mean(x[z] for x in rows)-r[z])>1.e-8 for z in ('H','old','new','f1','loss') if r[z] is not None):
            raise ValueError('Wrong per-receiver macro average')
    for key,r in index.items():
        panel,pool,rx,k,n,arm=key
        if abs(r['internal']+r['displacement']-r['loss'])>1.e-7:
            raise ValueError('Bad decomposition')
        q=index[panel,pool,rx,k,n,'raw']['count']
        if q!=r['count'] or (panel=='common' and q!=index[panel,pool,rx,20,n,'raw']['count']):
            raise ValueError('Unmatched physical counts')
        if n>6 and abs(2*r['old']*r['new']/max(1.e-10,r['old']+r['new'])-r['H'])>1.e-7:
            raise ValueError('H must be computed within a receiver first')
    for r in pairs:
        if r['group']!='all':
            continue
        key=('natural',r['pool'],r['rx'],r['k'],r['classes'])
        if r['wins']-r['losses']!=r['net'] or r['net']!=index[key+('pooled',)]['correct']-index[key+(r['arm'],)]['correct']:
            raise ValueError('Recovery totals do not match')
    checks=[]
    for pool,rx in panels:
        for k in K:
            for arm in NAMES:
                if arm=='R13' and k!=5:
                    continue
                def r(n,method=arm):
                    return index['natural',pool,rx,k,n,method]
                def minimum(role):
                    vals=[a['retention'] for a in retained if (a['pool'],a['rx'],a['k'],a['arm'],a['group'])==(pool,rx,k,arm,role)
                          and a['previous_correct']>0]
                    return min(vals) if vals else None
                old,hist=minimum('old'),minimum('history')
                loss=r(26)['loss']
                checks.append(dict(pool=pool,rx=rx,k=k,arm=arm,loss=loss,initial_min=old,history_min=hist,
                    under5=loss<=5,stable=loss<=8 and old>=95 and hist>=90,
                    h42=r(26)['H']-r(26,'R42')['H'],h88=r(26)['H']-r(26,'raw')['H'],
                    h13=r(26)['H']-r(26,'R13')['H'] if k==5 else None,
                    min_batch13=min(r(n)['batch']-r(n,'R13')['batch'] for n in STAGES[1:]) if k==5 else None))
    impacts=[]
    for panel,k,n in itertools.product(('natural','common'),K,STAGES[1:]):
        for control in ('raw','pagr','mean','pooled_direct','blocks','initial','R42'):
            candidate=[index[panel,p,r,k,n,'pooled'] for p,r in panels]
            refs=[index[panel,p,r,k,n,control] for p,r in panels]
            for metric in ('old','new','H','loss','f1','batch'):
                change=defaultdict(list)
                for a,b in zip(candidate,refs,strict=True):
                    change[a['rx']].append(a[metric]-b[metric])
                delta=np.array([mean(v) for v in change.values()])
                ci=(None,None)
                if len(delta)==5:
                    sample=np.array(list(itertools.product(range(5),repeat=5)))
                    ci=np.percentile(delta[sample].mean(1),[2.5,97.5])
                impacts.append(dict(panel=panel,k=k,classes=n,arm='pooled',control=control,metric=metric,
                    delta=delta.mean(),low=ci[0],high=ci[1],rx_positive=int((delta>0).sum()),
                    unit_positive=sum(a[metric]>b[metric] for a,b in zip(candidate,refs,strict=True)),
                    net=int(sum(a['correct']-b['correct'] for a,b in zip(candidate,refs,strict=True)))))
    matched={(r['panel'],r['k'],r['classes'],r['arm']):r for r in summary}
    def last(k,arm='pooled'):
        return matched['natural',k,26,arm]
    trigger=all(last(k)['H']>=last(k,'raw')['H']+.25 and last(k)['new']>=last(k,'raw')['new']
                and last(k)['loss']<=8 for k in (5,10,20)) and mean(
                    last(k)['H']-last(k,'pooled_direct')['H'] for k in (5,10,20))>0.
    return dict(names=NAMES,summary=summary,units=units,checks=checks,impacts=impacts,
                costs=costs,count=count,trigger=trigger)


def entry_groups(path,data):
    """Follow each new cohort on its own unchanged natural queries, from entry to the end."""
    devices=defaultdict(dict)
    with (path/'results/devices.csv').open(encoding='utf-8-sig') as f:
        for v in csv.DictReader(f):
            key=(v['pool'],v['rx'],int(v['k']),v['arm'],int(v['classes']))
            group=devices[key]
            if v['tx'] in group:
                raise ValueError('Repeated identity in a stage')
            group[v['tx']]=int(v['count']),float(v['recall'])
    rows=[]
    for item in data['checks']:
        pool,rx,k,arm=[item[v] for v in ('pool','rx','k','arm')]
        stages={n:devices[pool,rx,k,arm,n] for n in STAGES}
        previous=set()
        for n,start in stages.items():
            if len(start)!=n or not previous.issubset(start):
                raise ValueError('Earlier registrations changed')
            new=sorted(set(start)-previous)
            for m,last in stages.items():
                if m<n:
                    continue
                if any(last[name][0]!=start[name][0] for name in new):
                    raise ValueError('Inconsistent query counts for a registered identity')
                first=mean(start[name][1] for name in new)
                now=mean(last[name][1] for name in new)
                weak=min(new,key=lambda name:last[name][1])
                rows.append(dict(pool=pool,rx=rx,k=k,arm=arm,entry=n,classes=m,identities=len(new),
                                 initial=first,recall=now,loss=first-now,lowest=last[weak][1],tx=weak))
            previous=set(start)
    return rows


def cohort_summary(rows):
    lines=['### 已登记批次的遗忘与最弱单类','',
           '对各批从登记到末轮使用相同的自然查询。表内损失为登记时宏召回减去末轮宏召回，单位为百分点，负值表示改善。末轮新增的十类尚无后续批次。最低值取所有接收机和物理池中单个发射机的末轮召回，最后一列对各单元的最低召回取平均。','',
           '| K | 原六类损失 | 第 7 至 8 类损失 | 第 9 至 11 类损失 | 第 12 至 16 类损失 | 最低召回 % | 最低召回均值 % |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for k in K:
        tail=[r for r in rows if r['arm']=='pooled' and r['k']==k and r['classes']==26]
        minima=defaultdict(list)
        for r in tail:
            minima[r['pool'],r['rx']].append(r['lowest'])
        weak=[min(z) for z in minima.values()]
        costs=[mean(r['loss'] for r in tail if r['entry']==n) for n in STAGES[:-1]]
        lines.append('| '+str(k)+' | '+' | '.join(f'{v:.2f}' for v in costs+[min(weak),mean(weak)])+' |')
    return '\n'.join([*lines,'','[按批次、接收机和方法展开](cohorts.csv) · [逐发射机结果](results/devices.csv)'])


def describe(data):
    count=data['count']
    index={(r['panel'],r['k'],r['classes'],r['arm']):r for r in data['summary']}
    def table(headers,rows):
        return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [headers,['---:']*len(headers),*rows])
    lines=['## 四档预算的同条件对照','',
           '[交互图表](comparison.html) · [逐单元结果](results/units.csv) · [保持率](results/retained.csv) · [配对差](impacts.csv) · [稳定性](checks.csv)','',
           '每台接收机在各物理池分别算宏召回、H 和宏 F1，再对单元等权。旧损指原六类在初始阶段和当前全类竞争下的宏召回差。变化列均以联合支持库双路减去表头指定方法，单位为百分点。','']
    for panel,label in [('natural','每档各自的自然补集'),('common','四档预算的相同查询')]:
        values=[]
        for k,n in itertools.product(K,STAGES[1:]):
            def ref(a='pooled'):
                return index[panel,k,n,a]
            x=ref()
            values.append([k,n-6,*[f'{x[z]:.2f}' for z in ('old','new','H','f1','loss','batch')],
                           *[f"{x['H']-ref(a)['H']:+.2f}" for a in ('raw','pooled_direct','blocks','initial')],
                           f"{int(x['correct']):,} / {int(x['count']):,}"])
        lines.extend(['### '+label,'',table(['K','累计新增','原六类 %','累计新增 %','H %','宏 F1 %','旧损','本批 %',
                    'ΔH 对 R88','ΔH 对同法直通','ΔH 对分块','ΔH 对原六类供体','正确 / 总数'],values),''])
    lines.extend(['### 终点稳定性与开销','',
         '相邻保持以自然补集中上期正确的对应物理记录为分母，取所有有效阶段的最低值。稳定条件为初始六类损失不高于 8 个百分点，初始和历史新增的最低相邻保持分别达到 95% 与 90%。本轮额外经过 8 类阶段。',''])
    rows=[]
    for k in K:
        checks=[x for x in data['checks'] if x['k']==k and x['arm']=='pooled']
        costs=[x for x in data['costs'] if x['k']==k]
        last=[x for x in costs if x['classes']==26]
        rows.append([k,f"{sum(r['under5'] for r in checks)}/{count}",f"{sum(r['stable'] for r in checks)}/{count}",
                     f"{max(r['loss'] for r in checks):.2f}",f"{min(r['initial_min'] for r in checks):.2f}",
                     f"{min(r['history_min'] for r in checks):.2f}",f"{sum(r['fit_s'] for r in costs)/count:.2f}",
                     f"{mean(r['state_bytes'] for r in last)/2**20:.2f}",f"{1000*mean(r['one_s'] for r in last):.1f}"])
    lines.extend([table(['K','旧损≤5','满足稳定条件','最大旧损','初始最低 %','历史最低 %','累计拟合 s','状态 MiB','单包抽查 ms'],rows),'',
          '状态为累计支持快照的压缩大小，加载后按前缀重建。拟合与单包抽查包括同法对照，不含 PAMF 和 PAGR 前端推理。每行抽查一个包，持续吞吐需单独测量。','',
          'K1 缺少同身份的重复记录，采用单样本路径。K1、K5 的分块和联合只有一个库。K10 与 K20 各含 2、4 个互斥块。仅原六类供体的对照只改变末级异类参照及子带变换，分类仍用全部标签。','',
          ('区间按五台接收机聚类，每台先平均两池，枚举五次有放回抽样，取 2.5% 和 97.5% 分位数。' if count==10 else '开发组仅有两台接收机，报告逐机差值，不估算接收机分布的区间。'),'',
          '[全阶段汇总](results/summary.csv) · [逐类](results/devices.csv) · [日期与场景](results/slices.csv) · [配对纠错](results/pairs.csv) · [双路一致性](results/coherence.csv) · [成本](results/costs.csv) · [状态](results/verdict.json)'])
    return '\n'.join(lines)


def build(path):
    data=audit(path)
    cohorts=entry_groups(path,data)
    save(path/'cohorts.csv',cohorts)
    save(path/'checks.csv',data['checks'])
    save(path/'impacts.csv',data['impacts'])
    doc=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    with (path/'comparison.html').open('x',encoding='utf8') as f:
        f.write(doc.replace('__BUDGET__',payload))
    return describe(data)+'\n\n'+cohort_summary(cohorts)


if __name__=='__main__':
    print(build(Path(sys.argv[1])))
