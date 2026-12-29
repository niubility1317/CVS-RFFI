"""Public post-score tables for aligned SCALR. No estimator consumes these outputs."""
import csv
import json
import sys
from pathlib import Path
import numpy as np


def load(root,name):
    with (root/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def select(rows,**kw):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]


def one(rows,**kw):
    hit, = select(rows,**kw)
    return hit


def save(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def number(x):
    return None if x=='' else float(x)


def table(cols,rows):
    return '\n'.join('| '+' | '.join(map(str,x))+' |' for x in [cols,['---']+['---:']*(len(cols)-1),*rows])


def fmt(v,delta=False):
    if v in (None,''):
        return '—'
    return format(float(v),'+.2f' if delta else '.2f')


def boot(root,arms,primary):
    # Resample the same devices in both receivers and all variants, separately by original/arrival.
    d=load(root,'devices')
    d=select(d,scope='closed',classes=26)
    rx=sorted({r['rx'] for r in d})
    order=[r['tx'] for r in select(d,rx=rx[0],arm=primary)]
    rng=np.random.default_rng(20261230)
    indices=[rng.integers(i,j,size=(10000,j-i)) for i,j in ((0,6),(6,26))]
    def draw(key):
        rows=[]
        for unit in rx:
            bank=select(d,rx=unit,arm=key)
            assert [r['tx'] for r in bank]==order
            x=np.array([float(r['recall']) for r in bank])
            a,b=[x[q].mean(1) for q in indices]
            rows.append([a,b,2*a*b/np.maximum(a+b,1.e-10)])
        return np.mean(rows,axis=0)
    target=draw(primary)
    out=[]
    for a in arms:
        if a==primary:
            continue
        for k,v in zip(('old','new','H'),target-draw(a)):
            lo,hi=np.quantile(v,[.025,.975])
            out.append(dict(control=a,metric=k,low=lo,high=hi,positive=np.mean(v>0)))
    save(root/'results/paired_intervals.csv',out)
    return out


def main(root,*,extra_names=None):
    status=json.loads((root/'results/verdict.json').read_text(encoding='utf8'))
    assert status['status']=='SCORED' and status['changes']==0
    primary=status['candidate']
    d={k:load(root,k) for k in ('summary','units','retained','pairs','osr','roles','osr_changes','costs')}
    t=d['summary']
    names={'R42':'R42','R13':'R13','raw':'R88 直通','pagr':'仅恢复 PAMF','mean':'等权均分',
           'rank':'R97 分组排序','dual':'R97 联合','direct':'同法直通','anchor':'旧类估计',
           'transfer':'R98 联合'}
    names.update(extra_names if extra_names is not None else (json.loads(sys.argv[2]) if len(sys.argv)>2 else {}))
    arms=[k for k in names if any(r['arm']==k for r in t)]
    assert primary in arms
    order=[6,11,16,26]
    close=select(d['units'],scope='closed')
    final=one(t,arm=primary,classes=26)
    os=one(d['osr'],arm=primary,classes=26)
    q=[]
    for s in order:
        for a in arms:
            row=one(t,arm=a,classes=s)
            o=one(d['osr'],arm=a,classes=s)
            summary=dict(classes=s,arm=a,name=names[a])
            for k in ('old','new','H','loss','old_only','new_only','f1','floor','batch','history','correct'):
                summary[k]=row[k]
            for k in ('B','C','A','R','H','AUROC','OSCR','A_at10','true_accept','wrong_accept','false_accept'):
                summary['osr_'+k]=o[k]
            q.append(summary)
    save(root/'metrics.csv',q)
    intervals=boot(root,arms,primary)
    ret=select(d['retained'],scope='closed',arm=primary)
    p0=[]
    for rx in sorted({r['rx'] for r in close}):
        x=select(close,rx=rx)
        a=one(x,arm=primary,classes=26)
        batch=min(float(one(x,arm=primary,classes=i)['batch'])-float(one(x,arm='R13',classes=i)['batch'])
                  for i in order[1:])
        old,history=[min(float(v['retention']) for v in select(ret,rx=rx,group=g) if v['retention'])
                     for g in ('old','history')]
        h42,h13=[float(a['H'])-float(one(x,arm=b,classes=26)['H']) for b in ('R42','R13')]
        loss=float(a['loss'])
        p0.append(dict(rx=rx,H_vs_R42=h42,H_vs_R13=h13,batch_min_delta=batch,old_retention_min=old,
                       history_retention_min=history,loss=loss,P0=h42>=1 and h13>0 and batch>=-.5 and
                       loss<=8 and old>=95 and history>=90))
    save(root/'results/paired_p0.csv',p0)
    def delta(t,a,k):
        return float(one(t,arm=primary,classes=26)[k])-float(one(t,arm=a,classes=26)[k])
    lines=['## 闭集配对结果','',
           'P01 MIX03，两台接收机先各自计算类别宏召回和调和均值，再等权汇总。旧损为该方法初始六类召回减去末轮旧类召回，单位为百分点。正确数合计 52,697 条查询。','',
           table(['方法','6 类旧召回','11 类 H','16 类 H','26 类 H','末轮旧类','末轮新类','末轮旧损','宏 F1','正确数'],
                 [[names[a],fmt(one(t,arm=a,classes=6)['old']),*[fmt(one(t,arm=a,classes=i)['H']) for i in order[1:]],
                   *[fmt(one(t,arm=a,classes=26)[k]) for k in ('old','new','loss','f1')],one(t,arm=a,classes=26)['correct']] for a in arms]),'',
           '末轮主方法相对各对照的配对差。区间在旧类和新类内分别对设备重采样一万次，同一设备在两台接收机同时抽取，反映本面板中设备构成的影响。','',
           table(['参照','旧类差','新类差','H 差','H 差 95% 区间','旧损差','净正确'],
                 [[names[a],*[fmt(delta(t,a,k),True) for k in ('old','new','H')],
                   ' 至 '.join(fmt(one(intervals,control=a,metric='H')[k],True) for k in ('low','high')),
                   fmt(delta(t,a,'loss'),True),int(final['correct'])-int(one(t,arm=a,classes=26)['correct'])]
                  for a in arms if a!=primary]),'','### 注册稳定性','',
           table(['接收机','H 较 R42','H 较 R13','最小本批差较 R13','最低旧类保持','最低历史新增保持','旧损','P0'],
                 [[r['rx'],*[fmt(r[k]) for k in ('H_vs_R42','H_vs_R13','batch_min_delta','old_retention_min',
                   'history_retention_min','loss')],'通过' if r['P0'] else '未过'] for r in p0]),'']
    for rx in sorted({r['rx'] for r in close}):
        lines += ['#### 接收机 '+rx,'',
                  table(['在册数','旧类','累计新增','H','本批','历史新增','仅旧类排序','仅新增排序','旧损'],
                        [[i,*[fmt(one(close,rx=rx,arm=primary,classes=i)[k]) for k in
                          ('old','new','H','batch','history','old_only','new_only','loss')]] for i in order]),'']
    if (root/'results/donors.csv').exists():
        ds=select(load(root,'donors'),scope='closed')
        def dm(i,a,k):
            return np.mean([float(r[k]) for r in select(ds,classes=i,arm=a)])
        lines+=['### 共享域估计的身份排除对照','',
                '原始六类按两折轮流排除三类。分类仍保留全体支持，只有域估计的样本来源变化。下表是辅助分类器的结果。','',
                table(['在册数','旧支持估计','加入新支持','留出旧类差','本批差'],
                   [[i,fmt(dm(i,'before','old')),fmt(dm(i,'after','old')),
                     *[fmt(dm(i,'after',k)-dm(i,'before',k),True) for k in ('old','batch')]]
                    for i in order[1:]]),'']
    lines+=['## RX1-20 与冻结 OSR 的配合','',
            '每条记录只取当前提名对应的预计算验证分数，阈值固定为 0。B 为关闭拒识的已知准确率，C 为已知接收率，A 为已知识别正确且接收的比例，R 为未知拒识率。A@10 只作曲线诊断，指未知误收不超过 10% 时的最高 A。','',
            table(['26 类','B','C','A','R','开集 H','AUROC','OSCR','A@10','正确接收','误收未知'],
             [[names[a],*[fmt(one(d['osr'],arm=a,classes=26)[k]) for k in
               ('B','C','A','R','H','AUROC','OSCR','A_at10')],
               *[one(d['osr'],arm=a,classes=26)[k] for k in ('true_accept','false_accept')]] for a in arms]),'',
            table(['在册数','B','C','A','R','开集 H','AUROC','OSCR','正确损失'],
             [[i,*[fmt(one(d['osr'],arm=primary,classes=i)[k]) for k in
               ('B','C','A','R','H','AUROC','OSCR','loss')]] for i in order]),'']
    assert len(d['osr'])==status['open_rows'] and len(close)==2*len(d['osr'])
    proof=select(d['costs'],scope='closed',classes=26)
    lines+=['## 运行和证据','',
            f"已逐条核对 {status['paired_checks']} 行 R97 对照，身份变化 {status['changes']} 条。原始 R88 绑定拒识后的提名与验证分数均同 R182 一致。两台闭集接收机的末轮新增度量拟合平均 {np.mean([float(r['fit_s']) for r in proof]):.3f} 秒。该值不含 R88 历史状态、端到端特征提取和其他对照。", '',
            '[分设备](results/devices.csv) · [分日期及场景](results/slices.csv) · [改判](results/pairs.csv) · [相邻轮保留](results/retained.csv) · [开集分组](results/roles.csv) · [开集场景](results/osr_slices.csv) · [运行成本](results/costs.csv)']
    print('\n'.join(lines))


if __name__=='__main__':
    main(Path(sys.argv[1]))
