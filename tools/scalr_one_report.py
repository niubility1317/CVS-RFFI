"""Same-budget analysis of one physical support per identity. Aggregated inputs only."""
import json
from pathlib import Path
from statistics import mean
import sys

from scalr_pooled_report import read,save,STAGES


BASE=dict(raw='R88 直通',pagr='R88 恢复 PAMF',mean='R88 两路均值',
            block_direct='单块直通',blocks='单块双路',initial='R120 原六类估计末级统计',
            pooled_direct='R120 同法直通',pooled='R120 双路',R42='R42')
VIEWS=dict(BASE,view_direct='同法直通',view_six='仅原六类估计投影',view_mean='不抑制视图变化',
            view_neural='只加视图度量',view_physical='只加相位与子带',view_new='只改新增排序',
            view_no_angle='不加角度证据',view_metric='视图变化投影')
RESPONSES=dict(BASE,response_direct='R129 同法直通',response_flat='均匀背景',
               response_old='只改原六类',response_new='只改新增',response_mean='两路响应均值',
               response_free='允许组间改判',response_empirical='原类也用登记响应',response='登记响应校准')


PRECISION=dict(BASE,precision_direct='R131 同法直通',precision_six='仅原六类估计精度',
               precision_shared='所有包共用精度',precision_support='仅支持分包估计',
               precision_packet='仅查询分包估计',precision_free='不加收缩',
               precision_within='仅调整组内',precision='按包校准相位')


def audit(path):
    status=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))
    key=status['candidate']
    if key=='view_metric':
        labels,direct=VIEWS,'view_direct'
    elif key=='response':
        labels,direct=RESPONSES,'response_direct'
    elif key=='precision':
        labels,direct=PRECISION,'precision_direct'
    else:
        raise ValueError('Unexpected one-shot method')
    summary,units,retention,pairs=[read(path,key) for key in ('summary','units','retained','pairs')]
    panels=sorted(set((r['pool'],r['rx']) for r in units))
    if (len(panels) not in (2,10) or status['status']!='SCORED'
            or status['gate']!='disabled' or status['budgets']!=1 or status['common_rows']!=0
            or len(summary)!=len(STAGES)*len(labels) or
            len(units)!=status['rows'] or len(units)!=len(summary)*len(panels)):
        raise ValueError('Incomplete one-shot experiment')
    if not all(r['k']==1 and r['panel']=='natural' for r in summary+units):
        raise ValueError('Wrong enrollment budget')
    index={(r['pool'],r['rx'],r['classes'],r['arm']):r for r in units}
    lookup={(r['classes'],r['arm']):r for r in summary}
    if len(index)!=len(units) or len(lookup)!=len(summary):
        raise ValueError('Duplicate stage')
    for n in STAGES:
        for arm in labels:
            avg=lookup[n,arm]
            group=[index[p,r,n,arm] for p,r in panels]
            for z in ('count','correct'):
                if sum(m[z] for m in group)!=avg[z]:
                    raise ValueError('Wrong count')
            for z in ('H','new','old','loss','f1'):
                if avg[z] is not None and abs(mean(m[z] for m in group)-avg[z])>1.e-7:
                    raise ValueError('Expected an unweighted receiver average')
            for u in group:
                if abs(u['internal']+u['displacement']-u['loss'])>1.e-7:
                    raise ValueError('Wrong loss decomposition')
    rows=[]
    for p,rx in panels:
        for arm in labels:
            def low(group):
                return min(x['retention'] for x in retention if
                   (x['pool'],x['rx'],x['arm'],x['group'])==(p,rx,arm,group) and x['previous_correct'])
            m=index[p,rx,26,arm]
            old,hist=low('old'),low('history')
            rows.append(dict(pool=p,rx=rx,arm=arm,H=m['H'],loss=m['loss'],old_min=old,history_min=hist,
                             stable=old>=95 and hist>=90 and m['loss']<=8,under5=m['loss']<=5))
    for v in pairs:
        if v['group']=='all':
            a,b,n=v['pool'],v['rx'],v['classes']
            diff=index[a,b,n,key]['correct']-index[a,b,n,v['arm']]['correct']
            if diff!=v['net'] or diff!=v['wins']-v['losses']:
                raise ValueError('Unpaired corrections')
    delta=lambda k,ref:lookup[26,key][k]-lookup[26,ref][k]
    decision=dict(H=delta('H','pooled'),new=delta('new','pooled'),old=delta('old','pooled'),
                  H_direct=delta('H',direct),loss=lookup[26,key]['loss'])
    plastic=(decision['new']>=.5 if key=='view_metric' else
             decision['new']>=.25 and decision['old']>=0)
    passed=decision['H']>=.5 and plastic and decision['H_direct']>0 and decision['loss']<=8
    return dict(method=key,labels=labels,units=units,summary=summary,checks=rows,panels=panels,
                decision=dict(decision,passed=passed)),lookup


def markdown(data,lookup):
    key,labels=data['method'],data['labels']
    def table(header,rows):
        return '\n'.join('| '+' | '.join(map(str,v))+' |' for v in
                         [header,['---']+['---:']*(len(header)-1),*rows])
    def val(x):
        return '—' if x is None else f'{x:.2f}'
    statistics=('old','new','H','f1','batch','history','loss','floor')
    header=['原六类 %','累计新增 %','H %','宏 F1 %','本批 %','历史新增 %','旧损','最低单类 %']
    last=lookup[26,key]
    methods=[]
    for a,name in labels.items():
        if a in ('blocks','block_direct'):
            continue
        u=lookup[26,a]
        methods.append([name,*[val(u[z]) for z in statistics],
                        f"{int(u['correct']):,}",f"{int(last['correct']-u['correct']):+,}"])
    path=[]
    for n in STAGES:
        u=lookup[n,key]
        path.append([n,*[val(u[z]) for z in statistics],
                     val(u['internal']),val(u['displacement']),int(u['count'])])
    checks=[r for r in data['checks'] if r['arm']==key]
    return '\n\n'.join(['## 一条物理支持下的连续注册',
        '每个表格对每个池的每台接收机分别按身份取宏召回、计算 H，再对单元等权。旧损、内部损失和新增挤出均以百分点计。末轮最后一列为主方法相对该行多认对的条数。分块法只有一个块，与 R120 同法结果一致，原表保留。',
        table(['在册数',*header,'内部损失','新增挤出','总数'],path),
        table(['26 类对照',*header,'认对条数','净纠正'],methods),
        '### 各单元稳定性',
        table(['物理池','接收机','H %','旧损','初始最低保持 %','历史最低保持 %','稳定条件'],
              [[r['pool'],r['rx'],*[val(r[z]) for z in ('H','loss','old_min','history_min')],
                '通过' if r['stable'] else '未通过'] for r in checks]),
        '相邻保持使用上期正确的同一批物理记录。稳定条件要求初始保持率最低 95%、历史新增最低 90% 和末轮旧损至多 8 个百分点。最低单类列是逐单元最低召回的平均值。',
        '[逐类召回](results/devices.csv) · [同包变化](results/pairs.csv) · [逐批保持](results/retained.csv) · [时间与场景](results/slices.csv) · [成本](results/costs.csv)'])


def build(path):
    data,lookup=audit(path)
    html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    with (path/'comparison.html').open('x',encoding='utf8') as f:
        f.write(html.replace('__DATA__',payload))
    with (path/'decision.json').open('x',encoding='utf8') as f:
        json.dump(data['decision'],f,ensure_ascii=False,indent=2)
        f.write('\n')
    save(path/'stability.csv',data['checks'])
    return markdown(data,lookup)


if __name__=='__main__':
    print(build(Path(sys.argv[1])))
