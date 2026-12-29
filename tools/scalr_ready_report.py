"""Summarize paired timing samples for the frozen R120 decision function."""
import csv
import json
from pathlib import Path
import sys


def measurements(folder):
    source=folder/'results'
    verdict=json.loads((source/'verdict.json').read_text(encoding='utf8'))
    def read(name):
        with (source/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return [{k:v if k in ('rx','method') else float(v) for k,v in row.items()}
                    for row in csv.DictReader(f)]
    pooled=read('summary')
    detail=read('timing')
    checks=read('checks')
    panels={(x['k'],x['classes'],x['rx']):x for x in detail}
    ends={(x['k'],x['classes']):x for x in pooled}
    expected={(k,n,rx) for k in (5,10,20) for n in (6,8,11,16,26) for rx in ('1-1','14-7')}
    methods=('pooled','pooled_direct','raw','pagr')
    if not (verdict['status']=='SCORED' and len(panels)==len(detail)==verdict['rows']==30
        and set(panels)==expected and len(pooled)==len(ends)==15 and len(checks)==120
        and {(x['k'],x['classes'],x['rx'],x['method']) for x in checks}=={(*t,m) for t in expected for m in methods}):
        raise ValueError('Incomplete K5/K10/K20 measurements')
    for key,row in panels.items():
        if row['count']!=(64 if key[1]==26 else 8) or min(row[k] for k in
                ('ref_p50','fast_p50','front_p50','projection_mib','prep_s'))<=0:
            raise ValueError('Invalid timing or state size')
    for item in checks:
        ref=panels[item['k'],item['classes'],item['rx']]
        if (item['count']!=ref['count'] or abs(item['correct']-item['old_correct'])>item['different']
                or abs(item['correct']-item['frozen_correct'])>item['frozen_different']):
            raise ValueError('Invalid paired decision counts')
    for u in pooled:
        for key in ('count','faster','nonclose','rank_changes'):
            if u[key]!=sum(x[key] for x in detail if (x['k'],x['classes'])==(u['k'],u['classes'])):
                raise ValueError('Wrong pooled comparison')
    for key in ('different','frozen_different'):
        if verdict[key]!=sum(x[key] for x in checks):
            raise ValueError('Aggregate label check disagrees')
    if sum(r['count'] for r in pooled)!=verdict['packets'] or verdict['packets']!=576:
        raise ValueError('Unexpected packet count')
    return dict(detail=detail,pooled=pooled,checks=checks,verdict=verdict)


def build(folder):
    data=measurements(folder)
    text=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    with (folder/'comparison.html').open('x',encoding='utf8') as out:
        out.write(text.replace('__REPLAY__',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))))
    def table(h,rows):
        print('\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in [h,['---:']*len(h),*rows])+'\n')
    v=data['verdict']
    print('## 单包部署开销与判名一致性')
    print('\n同一包先做一次原始与恢复双路读出，随后交替运行原研究入口和快速入口。单位为 ms，倍数为两个分类中位数之比。端到端合计用各包分类时间与同一前端时间逐包相加后统计。')
    table(['K','类别','条数','旧分类 P50','快速分类 P50','倍数','合计 P50 旧','合计 P50 新','合计 P95 旧','合计 P95 新','快于旧版'],
          [[int(r['k']),int(r['classes']),int(r['count']),
            *[f'{r[k]:.2f}' for k in ('ref_p50','fast_p50','ratio','ref_total_p50','fast_total_p50','ref_total_p95','fast_total_p95')],
            int(r['faster'])] for r in data['pooled']])
    print('前四期每台抽 8 条，末轮每台抽 64 条。这里只检验数值一致性与计算成本，识别成绩见同一方法的全量预算实验。')
    print('\n### 26 类时登记与投影成本')
    table(['接收机','K','五期状态重建 s','本期准备 s','投影 MiB','前端 P50 ms','首选不同','完整排名不同'],
          [[r['rx'],int(r['k']),*[f'{r[k]:.2f}' for k in ('load_s','prep_s','projection_mib','front_p50')],
            int(sum(q['different'] for q in data['checks'] if q['rx']==r['rx'] and q['k']==r['k'] and q['classes']==26)),
            int(r['rank_changes'])] for r in sorted(data['detail'],key=lambda x:x['k']) if r['classes']==26])
    print('加载列含从各期增量重新构建五个快照的时间，同一行只执行一次。额外投影大小按缓存数组统计。未计入原模型、原注册状态和解释器的内存。')
    print('\n四列为联合支持双路、同法直通、R88 直通和 R88 恢复。')
    print(f"共 {4*v['packets']:,} 次首选比较，同输入快慢实现相差 {v['different']} 次，与此前 R120 批预测相差 {v['frozen_different']} 次。完整排名变化 {v['rank_changes']} 次，超过数值容差的包数为 {v['nonclose']}，最大绝对误差 {v['score_max']:.3g}。")


if __name__=='__main__':
    build(Path(sys.argv[1]))
