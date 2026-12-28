"""Build paired tables using only completed R97 scores."""
from pathlib import Path
from statistics import mean
import csv
import json
import sys

def report(root):
    res=root/'results'
    def load(name):
        with (res/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    def select(rows,**kwargs):
        return [r for r in rows if all(str(v)==str(r[k]) for k,v in kwargs.items())]
    def one(rows,**kwargs):
        row,=select(rows,**kwargs)
        return row
    def save(name,rows):
        with (res/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    def line(*values):
        print('| '+' | '.join(map(str,values))+' |')
    def header(*a):
        line(*a)
        line('---',*['---:']*(len(a)-1))
    def fmt(x):
        return f'{float(x):.2f}' if x not in ('',None) else '—'
    def delta(x,y):
        return f'{float(x)-float(y):+.2f}'
    def fields(r,keys):
        return [fmt(r[k]) for k in keys.split()]
    def total(rows,k):
        return sum(int(r[k]) for r in rows)
    def average(rows,k):
        return mean(float(r[k]) for r in rows)
    modes={'legacy':'未补偿窗口 · 原 PGT2','aligned':'补偿 24 点 · 重训 E'}
    arms={'raw':'原始 PAMF','pagr':'恢复 PAMF','mean':'等权平均','rank':'分组排序','dual':'双路联合'}
    gates={'raw':'原始验证','pagr':'恢复验证','add':'双路并列','consistent':'双路一致性'}
    sizes=(6,11,16,26)
    summary,units,pairs,opened,agreement,roles,identity,devices,costs=[load(k) for k in
        ['summary','units','pairs','open','agreement','open_roles','open_identity','devices','costs']]
    audit=json.loads((res/'diagnostics.json').read_text(encoding='utf8'))
    assert len(audit['replay'])==20
    assert len(units)==80 and len(opened)==32 and len(summary)==40
    closed,osr=[],[]
    for r in units:
        n=int(r['classes'])
        key={k:r[k] for k in ['mode','classes','rx','arm']}
        ds=select(devices,**key)
        assert len(ds)==n and sum(int(x['count']) for x in ds)==int(r['count'])
        assert abs(average(ds[:6],'recall')-float(r['old']))<1e-8
        if n>6:
            a,b=average(ds[:6],'recall'),average(ds[6:],'recall')
            assert abs(float(r['H'])-2*a*b/(a+b))<1e-8
            assert abs(float(r['loss'])-float(r['displacement'])-float(r['internal']))<1e-8
    for mode,title in modes.items():
        print(f'## {title}\n')
        print('### 闭集识别\n')
        header('方案','6 类旧召回','11 类 H','16 类 H','26 类 H','末轮旧类','末轮新类','旧损','宏 F1','最弱类')
        for arm,name in arms.items():
            rs=select(summary,mode=mode,arm=arm)
            v=one(rs,classes=26)
            line(name,fmt(one(rs,classes=6)['old']),*[fmt(one(rs,classes=n)['H']) for n in sizes[1:]],
                 *fields(v,'old new loss f1 floor'))
        for n in sizes:
            cur=select(summary,mode=mode,classes=n)
            a,b=one(cur,arm='raw'),one(cur,arm='pagr')
            for r in cur:
                row=dict(mode=mode,classes=n,arm=r['arm'],old=r['old'],new=r['new'],H=r['H'],loss=r['loss'],
                         correct=r['correct'],delta_old_vs_pagr=float(r['old'])-float(b['old']),
                         delta_old_vs_raw=float(r['old'])-float(a['old']),net_vs_raw=int(r['correct'])-int(a['correct']))
                for metric in ('new','H'):
                    for ref,tag in [(a,'raw'),(b,'pagr')]:
                        row[f'delta_{metric}_vs_{tag}']=float(r[metric])-float(ref[metric]) if n>6 else None
                closed.append(row)
        print('\n各接收机的 26 类结果，差值单位为百分点。旧类增益以原始路为参照，另列相对恢复路的变化。\n')
        header('接收机','旧类','新类','H','旧损','旧类较原始','旧类较恢复','新类较原始','H 较原始','净正确')
        for rx in ('1-1','14-7'):
            u=select(units,mode=mode,classes=26,rx=rx)
            d,a,b=[one(u,arm=k) for k in ('dual','raw','pagr')]
            line(rx,*fields(d,'old new H loss'),delta(d['old'],a['old']),delta(d['old'],b['old']),
                 delta(d['new'],a['new']),delta(d['H'],a['H']),int(d['correct'])-int(a['correct']))
        print('\n### RX1-20 未知拒识\n')
        print('每行使用完全相同的双路身份提名，四个阶段的 AUROC 以 % 表示。其余列为 26 类已知接收 C、正确接收 A、未知拒识 R、开集 H、正确损失 B−A 和 OSCR 面积。\n')
        header('验证证据','6 类 AUROC','11 类','16 类','26 类','C','A','R','开集 H','正确损失','OSCR')
        for g,name in gates.items():
            rs=select(opened,mode=mode,gate=g)
            end=one(rs,classes=26)
            line(name,*[fmt(one(rs,classes=n)['AUROC']) for n in sizes],*fields(end,'C A R H loss OSCR'))
        print('\n一致性相对两路并列的变化。末两列在相同的未知误收上限 10% 下比较正确接收，只作曲线诊断，不向运行时传回门限。\n')
        header('在册数','AUROC 差','A 差','R 差','开集 H 差','并列 A@10','一致 A@10')
        for n in sizes:
            a,b=[one(opened,mode=mode,classes=n,gate=g) for g in ('add','consistent')]
            aa,bb=[one(audit['bounds'],mode=mode,classes=n,gate=g) for g in ('add','consistent')]
            line(n,*[delta(b[k],a[k]) for k in ('AUROC','A','R','H')],fmt(aa['correct_at_10FAR']),fmt(bb['correct_at_10FAR']))
            for g in gates:
                r=one(opened,mode=mode,classes=n,gate=g)
                q=one(audit['bounds'],mode=mode,classes=n,gate=g)
                assert abs(q['auc']-float(r['AUROC']))<1e-7
                assert abs(float(r['A'])-100*int(r['true_accept'])/int(r['known']))<1e-7
                assert abs(float(r['R'])-100*(1-int(r['false_accept'])/int(r['unknown'])))<1e-7
                assert abs(float(r['B'])-float(one(identity,mode=mode,classes=n,arm='dual')['accuracy']))<1e-7
                osr.append(dict(r,correct_at_10FAR=q['correct_at_10FAR'],
                                best_R_C90_loss2=q['best_reject_under_protection']))
        x=select(agreement,mode=mode,classes=26)
        print('\n在 26 类阶段，两路身份首选一致率分别为'+
            '、'.join(f"{name} {fmt(one(x,group=k)['agreement'])}%" for name,k in
                     [('正确提名','correct'),('已知但错认','wrong_known'),('未知','unknown')])+'。\n')
        print('### 主要开销与注册保护\n')
        cs=select(costs,mode=mode,classes=26)
        cs=[r for r in cs if r['rx']!='1-20']
        print(f"两台闭集接收机末批双路拟合平均 {average(cs,'fit_s'):.2f} 秒，两路查询表征提取平均 {average(cs,'query_s_shared'):.2f} 秒。共享机器计时。\n")
        header('新增至','原始旧召回','恢复旧召回','双路旧召回','双路新增召回','一致性注册转化','全程未知误收')
        for n in sizes[1:]:
            trans=one(roles,mode=mode,classes=n,gate='consistent',group='batch')
            permanent=one(roles,mode=mode,classes=n,gate='consistent',group='permanent')
            line(n,*[fmt(one(summary,mode=mode,classes=n,arm=k)['old']) for k in ['raw','pagr','dual']],
                fmt(one(summary,mode=mode,classes=n,arm='dual')['new']),fmt(trans['reject_to_correct']),fmt(permanent['accept']))
        print()
    save('paired_summary',closed)
    save('open_comparison',osr)
    with (Path(__file__).parents[1]/'docs/PHASE2_METRIC_TRACKER_20261226.csv').open(encoding='utf-8-sig') as f:
        head,*rows=csv.reader(f)
    labels={r[0]:r[:6] for r in rows}
    with (root/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(head)
        def emit(code,r,key,base,name,scope,ref,den):
            writer.writerow(labels[code]+[ref,base[key],'记录','',name,modes[r['mode']],scope,'原始物理波形',
                 '2026092701 K5',r['classes'],r[key],ref,base[key],den,'results/'+('summary' if den==2 else 'open')+'.csv'])
        for r in summary:
            if r['classes']=='6':
                continue
            base=one(summary,mode=r['mode'],classes=r['classes'],arm='raw')
            for code,key in [('P04','new'),('P05','H'),('S01','loss'),('S02','internal'),('S03','displacement'),('S08','f1'),('S09','floor')]:
                emit(code,r,key,base,arms[r['arm']],'1-1、14-7','原始 PAMF',2)
        for r in opened:
            base=one(opened,mode=r['mode'],classes=r['classes'],gate='add')
            for code,key in [('O01','B'),('O02','C'),('O03','A'),('O04','loss'),('O06','R'),('O13','H'),('O14','AUROC'),('O15','OSCR')]:
                emit(code,r,key,base,gates[r['gate']],'RX1-20','双路并列',1)

if __name__=='__main__':
    report(Path(sys.argv[1]))
