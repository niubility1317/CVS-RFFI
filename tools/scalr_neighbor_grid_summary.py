"""Read independently scored R88 budget rows and the existing five-shot sequence."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

KS = (1, 5, 10, 20)
NS = (2, 5, 10, 20)


def load(root, name):
    with (root / 'results' / (name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(root, name, values):
    with (root / 'results' / (name+'.csv')).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=values[0].keys())
        w.writeheader()
        w.writerows(values)


def unit(r):
    return r['pool'], r['episode'], r['rx'], r['seed']


def generate(root):
    verdict = json.loads((root/'results/verdict.json').read_text(encoding='utf-8'))
    if verdict['status']!='SCORED' or verdict['readout']!='neighbor':
        raise ValueError('Requires a scored R88 budget run')
    plan = json.loads((root/'experiment.json').read_text(encoding='utf-8'))
    prior = root.parent / plan['parent_run_ids'][0]
    archived = {(unit(r),int(r['n'])):r for r in load(prior,'units') if r['arm']=='neighbor'}
    rows = load(root,'units')
    lookup = {(unit(r),int(r['k']),int(r['n']),r['arm']):r for r in rows}
    units = sorted({unit(r) for r in rows})
    count = len(units)
    if len(lookup)!=len(rows) or count*4!=len(plan['rows']):
        raise ValueError('Duplicate or missing unit')
    table, details = [], []
    for k in KS:
        for n in NS:
            section = []
            for key in units:
                r,b = (lookup[key,k,n,a] for a in ('forward','R42'))
                if r['count']!=b['count'] or abs(float(r['B'])-float(r['old'])-float(r['loss']))>1e-8:
                    raise ValueError('Invalid paired statistics')
                item = dict(zip(('pool','episode','rx','seed'),key))
                item.update(k=k,n=n,query_count=int(r['count']))
                for field in ('B','old','new','H','loss','internal','displacement','f1','floor','added','old_retention'):
                    item[field] = float(r[field])
                    item['delta_r42_'+field] = float(r[field])-float(b[field])
                for field in ('historical','historical_retention'):
                    item[field] = float(r[field]) if n>2 else None
                item['reverse_minus_forward_H'] = float(lookup[key,k,n,'reverse']['H'])-item['H'] if n==20 else None
                for field in ('old','new','H','loss'):
                    item['split_minus_original_'+field] = None
                if k==5 and n!=2:
                    old = archived[key,n]
                    if r['count']!=old['count']:
                        raise ValueError('Unmatched original query')
                    for field in ('old','new','H','loss'):
                        item['split_minus_original_'+field] = item[field]-float(old[field])
                    if n==20 and any(abs(float(lookup[key,k,n,'published'][f])-float(old[f]))>1e-7
                                     for f in ('old','new','H','f1')):
                        raise ValueError('Archived control does not reproduce original endpoint')
                details.append(item)
                section.append(item)
            agg = dict(k=k,n=n,units=count,query_count=sum(x['query_count'] for x in section))
            for field in list(section[0])[7:]:
                agg[field] = None if section[0][field] is None else mean(x[field] for x in section)
            agg.update(H_min=min(x['H'] for x in section), H_max=max(x['H'] for x in section),
                       H_wins=sum(x['delta_r42_H']>0 for x in section),
                       below_5pp=sum(x['loss']<5 for x in section), negative=sum(x['loss']<0 for x in section))
            table.append(agg)
    save(root,'panel',table)
    save(root,'matched',details)
    print('## 正序全矩阵\n')
    print(f'每格覆盖 {count} 个物理池与接收机组合，先在每个组合内按身份计算，再等权汇总。H 是旧类与累计新增类宏召回的调和均值。旧损为初始六类的 B 召回减去当前全类竞争的旧类召回。召回、H、F1 和各单元最低类召回均值用 % 表示，旧损及同条件差值用百分点表示。\n')
    print('| K | 累计新增 | 旧类 | 新类 | H | 旧损 | 宏 F1 | 最弱类均值 | H 较 R42 | H 胜出数 | 旧损 < 5 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for a in table:
        print('| {k} | {n} | {old:.2f} | {new:.2f} | {H:.2f} | {loss:+.2f} | {f1:.2f} | {floor:.2f} | {delta_r42_H:+.2f} | {H_wins}/{units} | {below_5pp}/{units} |'.format(**a))
    print('\n## 26 类终点与注册次序\n')
    print('内部损失按 B 减去只在旧类列中决策的召回计算，竞争损失为旧类受限召回减去全类旧类召回。负内部损失表示旧类内部识别有净改善。逆序差按逆序 H 减正序 H 计算。历史新增保持率以 N=10 判对的新增类记录为分母。\n')
    print('| K | B | 内部损失 | 竞争损失 | 本批召回 | 历史新增召回 | 历史新增保持率 | 旧类保持率 | 逆序 H 差 | 单元 H 范围 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for a in table:
        if a['n']==20:
            print('| {k} | {B:.2f} | {internal:+.2f} | {displacement:+.2f} | {added:.2f} | {historical:.2f} | {historical_retention:.2f} | {old_retention:.2f} | {reverse_minus_forward_H:+.2f} | {H_min:.2f} 至 {H_max:.2f} |'.format(**a))
    print('\nK=5 把首批 5 类拆为 2 类和 3 类，相对原序列的 H 变化分别为'+
          '、'.join(f" N={a['n']} 时 {a['split_minus_original_H']:+.3f} 个百分点" for a in table if a['k']==5 and a['n']>2)+'。原顺序的终点预测重评分与既有结果逐单元一致。')
    print('\n## 注册开销与历史遗忘\n')
    print('正序支持提取和拟合为五个阶段合计，回放文件为累计压缩增量，模型数组不含共享前端。单条使用合法支持预热两次后测十次，各单元中位数及 P95 再求均值。遗忘取该批历次宏召回峰值减去末轮召回，再按单元平均。\n')
    print('| K | 提取 / 秒 | 拟合 / 秒 | 数组 / MB | 回放 / MB | 回载 / 秒 | 单条 / ms | P95 / ms | 首批遗忘 | 第二批遗忘 | 第三批遗忘 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    costs, cohorts = load(root,'costs'), load(root,'cohorts')
    for k in KS:
        runs = [a for a in costs if int(a['k'])==k and a['order']=='forward']
        last = [a for a in runs if int(a['n'])==20]
        values = [sum(float(a[f]) for a in runs)/count for f in ('feature_s','fit_s')]
        values.extend(mean(float(a[f]) for a in last)/(1e6 if f.endswith('bytes') else 1)
                      for f in ('array_bytes','checkpoint_bytes','reload_s','median_ms','p95_ms'))
        values.extend(mean(float(a['forgetting']) for a in cohorts if a['arm']=='forward' and
                      int(a['k'])==k and int(a['n'])==20 and int(a['first'])==n) for n in NS[:-1])
        print(f"| {k} | "+' | '.join(f'{v:.2f}' for v in values)+' |')
    print('\n[交互看板](comparison.html) · [全矩阵](results/panel.csv) · [逐单元配对](results/matched.csv) · [各批历史](results/cohorts.csv) · [按场景和日期](results/slices.csv) · [逐设备](results/devices.csv) · [注册与推理开销](results/costs.csv)\n')


def combined(dev,replication,target):
    """Two distinct protocols in a single offline view. Avoid pooling the development rows."""
    from tools.scalr_budget_report import HTML
    runs = [('P01 MIX03',dev),('P02/P03 MIX02',replication)]
    panel,chart = [],dict(neighbor=True,replication=True,units=[],costs=[],cohorts=[])
    options = []
    for label,folder in runs:
        rows = load(folder,'panel')
        if len(rows)!=16:
            raise ValueError('Incomplete support x class matrix')
        panel.extend(dict(scope=label,**r) for r in rows)
        for key in ('units','costs','cohorts'):
            chart[key].extend(load(folder,key))
    with target.with_suffix('.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=panel[0].keys())
        writer.writeheader()
        writer.writerows(panel)
    options.append('<option value="P01">P01 开发组 · 2 个单元</option>')
    for pool in ('P02','P03'):
        options.append(f'<option value="{pool}">{pool} · 5 个单元</option>')
    for pool,rx in sorted({(r['pool'],r['rx']) for r in chart['units']}):
        options.append(f'<option>{pool} / {rx}</option>')
    html = HTML.replace('__HEADING__','R88 · WiSig').replace('__OPTIONS__',''.join(options))
    html = html.replace('全部单元等权','P02 + P03 复核组 · 10 个单元')
    html = html.replace('每类给多少条支持，怎样注册新设备？','R88 在不同支持预算和新类数量下的表现')
    html = html.replace('<label>接收机<select','<label>评价范围<select')
    html = html.replace('固定原观测、冻结 PAMF、关闭拒识。','默认显示 P02、P03 的 10 个复核单元。P01 采用不同种子与场景组合，单独展示。冻结 PAMF，关闭拒识和恢复。')
    title = target.stem
    html = (html.split('<footer>')[0]+'<footer>'+f'<a href="{title}.md">综合报告</a>　<a href="{title}.csv">全部预算表</a>　'+
            '　'.join(f'<a href="../automation_reports/CV-SincNet/{folder.name}/report.md">{label} 详细报告</a>' for label,folder in runs)+
            '</footer>'+html.split('</footer>')[1])
    with target.with_suffix('.html').open('x',encoding='utf-8') as stream:
        stream.write(html.replace('__DATA__',json.dumps(chart,ensure_ascii=False,allow_nan=False).replace('</','<\\/')))


if __name__=='__main__':
    generate(Path(sys.argv[1]))
