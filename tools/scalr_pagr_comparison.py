"""Post-score decomposition of the matched PGT2 rows. No fitting or threshold selection."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys


def report(root):
    results = root/'results'
    status = json.loads((results/'verdict.json').read_text(encoding='utf8'))
    assert status['status']=='SCORED' and status['rows']==32 and status['terminal_queries']==52697
    arms = ['S0Q0','PGT2_F','PGT2_W','PGT2']
    names = ['原始 R88','仅恢复 PAMF 输入','仅恢复物理波形','完整 PGT2']
    def read(key):
        with (results/(key+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    def save(key,rows):
        with (results/(key+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    units,paired,devices,slices,costs=[read(k) for k in ('units','paired','devices','slices','costs')]
    for r in units:
        assert abs(float(r['internal'])+float(r['displacement'])-float(r['loss']))<1e-6
        vals=[float(t['recall']) for t in devices if all(t[k]==r[k] for k in ('path','n','rx'))]
        assert len(vals)==6+int(r['n']) and abs(mean(vals[:6])-float(r['old']))<1e-6
        if int(r['n']):
            a,b=mean(vals[:6]),mean(vals[6:])
            assert abs(2*a*b/(a+b)-float(r['H']))<1e-6
    def line(*a):
        print('| '+' | '.join(map(str,a))+' |')
    def header(*names):
        line(*names)
        line('---',*['---:']*(len(names)-1))
    def delta(x):
        return f'{x:+.2f}'
    def fmt(x):
        return '—' if x is None else f'{x:.2f}'
    def get(table,n,arm,**kw):
        return [r for r in table if int(r['n'])==n and r['path']==arm and all(r[k]==v for k,v in kw.items())]
    def avg(rows,key):
        return mean(float(r[key]) for r in rows) if all(r[key] for r in rows) else None
    scenes=['高仰角郊区','中仰角郊区','低仰角郊区','高仰角城市','中仰角城市','低仰角城市']
    groups=[('两机等权',units,{})]+[(r,units,dict(rx=r)) for r in ('1-1','14-7')]
    groups += [(s,slices,dict(axis='scene',value=str(i))) for i,s in enumerate(scenes)]
    groups += [(s,slices,dict(axis='day',value=str(i))) for i,s in enumerate(('03/01','03/08','03/15','03/23'))]
    compare=[]
    def factors(values):
        a,f,w,b=values
        return dict(raw=a,pamf=f,wave=w,full=b,net=b-a,pamf_only=f-a,wave_only=w-a,
                    interaction=b-f-w+a,pamf_contribution=(f-a+b-w)/2,wave_contribution=(w-a+b-f)/2)
    for n in [0,5,10,20]:
        for name,tab,kw in groups:
            blocks=[get(tab,n,a,**kw) for a in arms]
            assert all(b and {t['rx']:t['count'] for t in b}=={t['rx']:t['count'] for t in blocks[0]} for b in blocks)
            for metric in ('H','old','new','f1','accuracy') if n else ('old','f1','accuracy'):
                values=[avg(b,metric) for b in blocks]
                if None in values:
                    continue
                compare.append(dict(group=name,classes=6+n,metric=metric,queries=sum(int(t['count']) for t in blocks[0]),
                                    **factors(values)))
    save('comparison',compare)
    print('## 同输入四路对照\n')
    print('两台接收机分别按身份求宏召回，再算旧类和累计新增类的调和均值 H，最后等权汇总。召回、H、宏 F1 和最弱类召回的单位为 %，差值与旧损为百分点。6 类时显示初始旧类召回。\n')
    header('处理方式','6 类召回','11 类 H','16 类 H','26 类 H','26 类旧召回','26 类新召回','宏 F1','最弱类','旧损')
    for arm,name in zip(arms,names):
        line(name,*[fmt(avg(get(units,n,arm),key)) for n,key in [(0,'old'),(5,'H'),(10,'H'),(20,'H'),(20,'old'),(20,'new'),(20,'f1'),(20,'floor'),(20,'loss')]])
    print('\n## 26 类时各分支的影响\n')
    print('把 PAMF 输入与物理波形的恢复分别开关。分支贡献为该分支在另一路关闭和开启时的两次增量的均值，两项之和为完整恢复减原始。交互项为两路同时开启的增量减去各自单独开启的增量，已均分计入两项贡献。\n')
    header('指标','仅 PAMF 差','仅波形差','交互项','PAMF 贡献','波形贡献','净变化')
    for field,name in [('H','H'),('old','旧类召回'),('new','新增召回'),('f1','宏 F1')]:
        r,=[t for t in compare if t['classes']==26 and t['group']=='两机等权' and t['metric']==field]
        line(name,*[delta(r[k]) for k in ('pamf_only','wave_only','interaction','pamf_contribution','wave_contribution','net')])
    print('\n## 26 类分组 H\n')
    header('分组','查询数','原始','仅 PAMF','仅波形','完整恢复','完整减原始')
    for r in compare:
        if r['metric']=='H' and r['classes']==26:
            line(r['group'],r['queries'],*[fmt(r[k]) for k in ('raw','pamf','wave','full')],delta(r['net']))
    print('\n## 完整恢复相对原始的逐条变化\n')
    header('在册类数','分组','查询数','纠正','误改','净正确','改判总数')
    for n in (0,5,10,20):
        for k,name in [('all','全部'),('old','旧类'),('new','新增')]:
            g=[r for r in paired if int(r['n'])==n and r['role']==k]
            if not g or (n<20 and k!='all'):
                continue
            numbers=[sum(int(r[t]) for r in g) for t in ('count','wins','losses','net','changed')]
            assert numbers[1]-numbers[2]==numbers[3]
            if k=='all':
                correct=lambda arm:sum(int(r['correct']) for r in get(units,n,arm))
                assert correct('PGT2')-correct('S0Q0')==numbers[3]
            line(6+n,name,*numbers)
    print('\n## 旧损与成本\n')
    print('旧损按各自初始旧类召回减末轮旧类召回。内部损失只比较旧类的排序，跨组挤出记录允许新类竞争增加的失分。耗时按接收机平均，查询特征仅提取一次。\n')
    header('处理方式','内部损失','跨组挤出','旧损','支持提取 / 秒','拟合 / 秒','查询提取 / 秒','四阶段判别 / 秒')
    for a,name in zip(arms,names):
        sub=[r for r in costs if r['path']==a]
        line(name,*[fmt(avg(get(units,20,a),k)) for k in ('internal','displacement','loss')],
             *[fmt(avg(sub,k)*(1 if k=='query_feature_s_shared' else 4)) for k in ('feature_s','fit_s','query_feature_s_shared','decision_s')])
    path=Path(__file__).resolve().parents[1]/'docs/PHASE2_METRIC_TRACKER_20261226.csv'
    with path.open(encoding='utf-8-sig') as f:
        header,*body=csv.reader(f)
    template={r[0]:r[:6] for r in body}
    with (root/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        for n in (5,10,20):
            for arm,name in list(zip(arms,names))[1:]:
                for code,k in [('P04','new'),('P05','H'),('S01','loss'),('S02','internal'),('S03','displacement'),('S08','f1'),('S09','floor')]:
                    ref=avg(get(units,n,'S0Q0'),k)
                    value=avg(get(units,n,arm),k)
                    w.writerow(template[code]+['同窗 R88',ref,'记录','',name,'P01 MIX03 旧窗','1-1、14-7',arm,'2026092701 K5',6+n,value,'S0Q0',ref,2,'results/units.csv'])


if __name__=='__main__':
    report(Path(sys.argv[1]))
