"""Independent checks, physical receiver contrasts and plots for the equal-shot rank experiment."""
from collections import defaultdict
import itertools
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from scalr_pooled_report import read, save, STAGES


LABELS = dict(raw='R88 直通',pagr='R88 恢复',R42='R42',pooled_direct='R120 直通',pooled='R120 联合库',
              free_direct='放开竞争直通',free_paired='放开竞争双路',
              share_old='只多用旧类统计',share_new='只多用新类统计',
              share_scatter='只共享类内散布',share_centers='只共享类中心',
              rank_direct='保护性重排直通',rank_paired='保护性重排双路')
PRIMARY='rank_paired'
PROTECTED=('share_old','share_new','share_scatter','share_centers','rank_direct',PRIMARY)
CONTRASTS={
    'protected':{PRIMARY:1,'pooled':-1},
    'pagr':{PRIMARY:1,'rank_direct':-1},
    'raw':{PRIMARY:1,'raw':-1},
    'versus_free':{PRIMARY:1,'free_paired':-1},
    'old_extra':{'share_old':1,'pooled':-1},
    'new_extra':{'share_new':1,'pooled':-1},
    'old_new_interaction':{PRIMARY:1,'pooled':1,'share_old':-1,'share_new':-1},
    'scatter':{'share_scatter':1,'pooled':-1},
    'centers':{'share_centers':1,'pooled':-1},
    'metric_interaction':{PRIMARY:1,'pooled':1,'share_scatter':-1,'share_centers':-1}}


def paired(index,panels,k):
    receivers=sorted({rx for _,rx in panels})
    positions=[[i for i,(_,r) in enumerate(panels) if r==rx] for rx in receivers]
    draws=None
    if len(panels)==10:
        if len(receivers)!=5 or any(len(ix)!=2 for ix in positions):
            raise ValueError('Expected five receivers with two physical pools')
        draws=np.asarray(list(itertools.product(range(5),repeat=5)))
    for n in STAGES[1:]:
        for name,coef in CONTRASTS.items():
            for metric in ('old','new','H','f1','loss','old_only','new_only','batch','history'):
                if n==8 and metric=='history':
                    continue
                z=np.asarray([sum(w*index['natural',k,n,arm,p,r][metric] for arm,w in coef.items())
                              for p,r in panels])
                per_rx=np.array([z[ix].mean() for ix in positions])
                low,high=(None,None) if draws is None else np.percentile(per_rx[draws].mean(1),[2.5,97.5])
                yield dict(k=k,classes=n,contrast=name,metric=metric,delta=float(z.mean()),
                           low=low,high=high,positive=int((z>1.e-9).sum()),cells=len(z),
                           rx_positive=int((per_rx>1.e-9).sum()),receivers=len(receivers),
                           cell_min=float(z.min()),cell_max=float(z.max()))


def audit(path):
    outcome=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))
    units,summary,retained,pairs,costs=(read(path,name) for name in ('units','summary','retained','pairs','costs'))
    budgets=sorted({int(r['k']) for r in units})
    panels=sorted({(r['pool'],r['rx']) for r in units})
    modes=['natural','common'] if len(budgets)>1 else ['natural']
    expected=len(budgets)*len(LABELS)*len(STAGES)*len(panels)
    if (budgets not in ([10],[20],[10,20]) or len(panels) not in (2,10) or
            outcome['status']!='SCORED' or outcome['candidate']!=PRIMARY or outcome['gate']!='disabled'
            or outcome['rows']!=expected or outcome['common_rows']!=expected*(len(modes)-1)
            or len(units)!=expected*len(modes) or len(summary)*len(panels)!=len(units)):
        raise ValueError('Missing protected budget rows')
    if len(costs)*len(LABELS)!=expected or any(c['support']!=c['k']*c['classes'] for c in costs):
        raise ValueError('Unmatched physical enrollment')
    def key(r):
        return r['panel'],r['k'],r['classes'],r['arm']
    results={key(r):r for r in summary}
    index={(*key(r),r['pool'],r['rx']):r for r in units}
    if len(results)!=len(summary) or len(index)!=len(units):
        raise ValueError('Duplicate outputs')
    for mode,k,n,a in itertools.product(modes,budgets,STAGES,LABELS):
        avg=results[mode,k,n,a]
        source=[index[mode,k,n,a,p,r] for p,r in panels]
        for field in ('count','correct'):
            if sum(t[field] for t in source)!=avg[field]:
                raise ValueError('Wrong packet counts')
        for field in ('H','new','old','loss','old_only','new_only','f1'):
            if avg[field] is not None and abs(mean(t[field] for t in source)-avg[field])>1.e-7:
                raise ValueError('Wrong macro average')
        for x in source:
            p,r=x['pool'],x['rx']
            if abs(x['loss']-x['internal']-x['displacement'])>1.e-7:
                raise ValueError('Wrong loss decomposition')
            ref='pooled_direct' if a=='rank_direct' else 'pooled'
            anchor=index[mode,k,n,ref,p,r]
            if x['count']!=anchor['count'] or (mode=='common' and
                    x['count']!=index['natural',max(budgets),n,ref,p,r]['count']):
                raise ValueError('The active prefix has unequal query panels')
            if a in PROTECTED and any(abs(x[field]-anchor[field])>1.e-8
                                     for field in ('old','old_only','loss','displacement')):
                raise ValueError('An incumbent decision changed')
    for r in pairs:
        if r['group']=='all':
            mode,k,n,p,rx='natural',r['k'],r['classes'],r['pool'],r['rx']
            net=index[mode,k,n,PRIMARY,p,rx]['correct']-index[mode,k,n,r['arm'],p,rx]['correct']
            if r['net']!=net or net!=r['wins']-r['losses']:
                raise ValueError('Wrong paired corrections')
        if r['group']=='old' and r['arm']=='pooled' and (r['wins'] or r['losses']):
            raise ValueError('A previously correct or incorrect incumbent decision changed')
    groups=defaultdict(list)
    for q in retained:
        if q['previous_correct']:
            groups[q['k'],q['pool'],q['rx'],q['arm'],q['group']].append(q['retention'])
    decisions={}
    checks=[]
    effects=[]
    for k in budgets:
        for (p,r),a in itertools.product(panels,LABELS):
            row=index['natural',k,26,a,p,r]
            old,hist=(min(groups[k,p,r,a,v]) for v in ('old','history'))
            checks.append(dict(k=k,pool=p,rx=r,arm=a,old_min=old,history_min=hist,loss=row['loss'],
                               stable=old>=95 and hist>=90 and row['loss']<=8,under5=row['loss']<=5))
        last=results['natural',k,26,PRIMARY]
        def gain(name,reference='pooled'):
            return last[name]-results['natural',k,26,reference][name]
        cap=max(t['loss'] for t in checks if t['k']==k and t['arm']==PRIMARY)
        ok=(gain('H')>=.1 and gain('new')>=.2 and abs(gain('old'))<1.e-8
            and gain('H','rank_direct')>0 and cap<=5)
        decisions[str(k)]=dict(H=gain('H'),new=gain('new'),old=gain('old'),H_direct=gain('H','rank_direct'),
                               max_loss=cap,loss=last['loss'],passed=ok)
        effects.extend(paired(index,panels,k))
    return dict(labels=LABELS,method=PRIMARY,control='pooled',budgets=budgets,panels=panels,
                stages=STAGES,modes=modes,summary=summary,units=units,checks=checks,
                decisions=decisions),effects,results


def markdown(data,results,effects):
    lines=['## 相同支持数的五期对照','每个物理池内按接收机分别计算身份宏召回和 H，再等权。旧损和分差为百分点。两档同时计算时，用较大登记预算的查询交集检查预算效应。各自的晋级条件、逐包纠错和稳定性按每档自己的查询补集独立统计。']
    def table(head,rows):
        return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [head,['---']+['---:']*(len(head)-1),*rows])
    def values(row,fields):
        return ['—' if row[k] is None else f'{row[k]:.3f}' for k in fields]
    fields=['old','new','H','f1','history','batch','loss']
    heads=['原六类 %','新增 %','H %','宏 F1 %','历史新增 %','本批 %','旧损']
    if len(data['budgets'])==2:
        lines.append(table(['共同查询 · 每类','条数',*heads,'正确数'],[
            [k,int(z['count']),*values(z,fields),int(z['correct'])]
            for k in data['budgets'] for z in (results['common',k,26,PRIMARY],)]))
    for k in data['budgets']:
        lines.append(f'### 每台设备 {k} 条支持')
        main=results['natural',k,26,PRIMARY]
        lines.append(table(['在册数',*heads,'内部损失','挤出','记录数'],[
            [n,*values(row,fields+['internal','displacement']),int(row['count'])]
            for n in STAGES for row in (results['natural',k,n,PRIMARY],)]))
        lines.append(table(['26 类方案',*heads,'正确数','主方法净增加'],[
            [label,*values(z,fields),int(z['correct']),f"{int(main['correct']-z['correct']):+d}"]
            for a,label in LABELS.items() for z in (results['natural',k,26,a],)]))
        rows=[]
        for metric in ['new','H']:
            lookup={t['contrast']:t['delta'] for t in effects if t['k']==k and
                    t['classes']==26 and t['metric']==metric}
            for title,first,second,inter in [('旧类与新类','old_extra','new_extra','old_new_interaction'),
                                               ('类内散布与中心','scatter','centers','metric_interaction')]:
                rows.append([title,'新增' if metric=='new' else 'H',
                             *[f'{lookup[j]:+.3f}' for j in (first,second,inter,'protected')]])
        lines.append(table(['跨块共享的两项','指标','第一项','第二项','交互','联合'],rows))
        lines.append('两组分别检验哪些设备可以贡献超出本块的支持，以及这些支持可以更新哪些统计量。所有方案的末级图库都访问本机同一批完整登记，交互为联合变化减去两项单独变化。')
        lines.append(table(['物理池','接收机','最低原类保持 %','最低历史保持 %','旧损','稳定条件'],[
            [r['pool'],r['rx'],*values(r,['old_min','history_min','loss']),'达到' if r['stable'] else '未达到']
            for r in data['checks'] if r['k']==k and r['arm']==PRIMARY]))
    lines.append('相邻保持以同一批上期判对的物理记录为分母。稳定条件为原六类保持至少 95%、历史新增保持至少 90%、旧损至多 8 点。跨池时按五台接收机聚类后枚举有放回重采样的 2.5% 与 97.5% 分位数，两机阶段只列实测差。')
    lines.append('[分设备](results/devices.csv) · [纠正和误伤](results/pairs.csv) · [相邻保持](results/retained.csv) · [日期与场景](results/slices.csv) · [拟合和读出成本](results/costs.csv)')
    return '\n\n'.join(lines)


def build(folder):
    data,effects,results=audit(folder)
    html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    with (folder/'comparison.html').open('x',encoding='utf8') as f:
        f.write(html.replace('__DATA__',json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False)))
    with (folder/'decision.json').open('x',encoding='utf8') as f:
        json.dump(data['decisions'],f,ensure_ascii=False,indent=2)
        f.write('\n')
    save(folder/'stability.csv',data['checks'])
    save(folder/'effects.csv',effects)
    return markdown(data,results,effects)


if __name__=='__main__':
    print(build(Path(sys.argv[1])))
