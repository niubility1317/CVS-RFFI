"""Produce only aggregate tables from completed, independently scored run outputs."""
import argparse
import csv
import json
import math
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def flatten(record):
    flat = {}
    for k,v in record.items():
        if isinstance(v,dict):
            flat.update({k+'_'+name:val for name,val in v.items()})
        else:
            flat[k] = v
    return flat


def export(path,records):
    data = [flatten(r) for r in records]
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader()
        writer.writerows(data)


def pct(x):
    return '—' if x is None else f'{100*x:.2f}'


def result_table(rows,keys):
    return '\n'.join('| '+str(r['n'])+' | '+r['arm']+' | '+' | '.join(pct(r.get(k)) for k in keys)+' |'
                     for r in rows)


def report(folder, source, ref):
    status = read(source/'status.json')
    rows = read(source/'metrics.json')
    devices = read(source/'devices.json')
    pairs = read(source/'pairs.json')
    training = source.parents[1]/status['costs']['source']
    sat = read(training/'summary/built.json')
    costs = status['costs']['records']
    arms = status['arms']
    allrows = [r for r in rows if r['subset']=='all']
    nset = [6,11,16,26]
    assert status['complete'] and status['queries']==1728 and status['predictions']==4
    assert sat['views']==780 and not sat['read_query'] and len(costs)==8
    assert len(arms)==6 and len(rows)==216 and len(devices)==864 and len(pairs)==20
    assert len({(r['n'],r['arm'],r['subset']) for r in rows})==216
    assert len({(r['n'],r['arm'],r['tx']) for r in devices})==864
    base = {(r['n'],r['subset']):r for r in read(ref) if r['arm']=='locked_joint'}
    assert len(base)==36
    for r in rows:
        if r['arm']=='OSR-R158':
            for k in ['B','C','A','R','auc','H','loss','oscr']:
                old = base[r['n'],r['subset']][k]
                assert old==r[k] or math.isclose(old,r[k],abs_tol=1e-10), (k,r['n'],r['subset'])
    bykey = {(r['n'],r['arm']): r for r in allrows}
    for n in nset:
        b = bykey[n,'OSR-R158']
        for arm in arms:
            r = bykey[n,arm]
            assert r['known']==48*n and r['unknown']==48*(36-n)
            assert math.isclose(r['C'],r['A']+r['W'],abs_tol=1e-10)
            if arm.startswith('R88+'):
                assert r['B']==b['B']
            if arm=='R88+CPAR':
                assert all(r[k]==bykey[n,'CPAR'][k] for k in ['auc','C','R'])
        for pair in (x for x in pairs if x['n']==n):
            r = bykey[n,pair['arm']]
            assert abs(r['auc']-b['auc']-pair['auc_delta'])<1e-9
            assert round((r['A']-b['A'])*r['known'])==pair['correct_gained']-pair['correct_lost']
            assert round((b['R']-r['R'])*r['unknown'])==pair['false_accept_added']-pair['false_accept_removed']
    resources = []
    log = (training/'run.log').read_text(encoding='utf-8').splitlines()
    losses = {}
    for line in log:
        parts = line.split()
        if len(parts)==5 and parts[0] in ('CPAR','JRFFP-SC') and parts[2]=='800':
            key = ('cpar' if parts[0]=='CPAR' else 'jr',int(parts[1]))
            losses[key] = [float(x) for x in parts[3:]]
    assert len(losses)==8
    for r in costs:
        exposure = r['sat_exposure']
        assert min(exposure)>0 and sum(exposure)==800*(5*r['classes'] if r['method']=='cpar' else 32)
        ce, con = losses[r['method'],r['classes']]
        resources.append({k:v for k,v in r.items() if k not in ('names','sat_exposure')}
                         | dict(zip(sat['scenes'],exposure,strict=True))
                         | dict(final_ce=ce,uniform_ce=1.68*math.log(r['classes']),final_contrast=con))
    dst = folder/'results'
    dst.mkdir(exist_ok=True)
    for name,data in [('overall',allrows),('metrics',rows),('devices',devices),('pairs',pairs),('resources',resources)]:
        export(dst/(name+'.csv'),data)
    templates = Path(__file__).with_name('rffi_compare.html').read_text(encoding='utf-8')
    keep = ['n','arm','subset','B','C','A','R','W','H','auc','oscr','loss','joint','known','unknown']
    panel = json.dumps([{k:r.get(k) for k in keep} for r in rows],separators=(',',':'),ensure_ascii=False)
    (folder/'compare.html').write_text(templates.replace('/*DATA*/[]',panel),encoding='utf-8')
    summary = ['## 四轮实测','',
        '各率和面积以 % 表示，损失单位为百分点。闭集只看注册设备，已知接收含错认，正确接收同时要求接收和身份正确。开集 H 为正确接收与未知拒识的调和平均。OSCR 同时反映身份与拒识，AUROC 只衡量成员分数的排序。','',
        '| 注册数 | 方法 | AUROC | 闭集 | 已知接收 | 正确接收 | 接受错认 | 未知拒识 | 损失 | 开集 H | OSCR |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        result_table(allrows,['auc','B','C','A','W','R','loss','H','oscr']),'',
        '## 末轮配对差异','',
        '以 R158 为参照，差值为对应方法减去 R158。正数表示该项增加。区间只反映本面板设备重采样的离散程度，训练种子、接收机和日期均固定。','',
        '| 方法 | AUROC 差（百分点） | 95% 区间 | 净正确接收（条） | 净未知误收（条） |',
        '|---|---:|---:|---:|---:|']
    for p in pairs:
        if p['n']==26:
            summary.append(f"| {p['arm']} | {100*p['auc_delta']:+.2f} | [{100*p['lo']:+.2f}, {100*p['hi']:+.2f}] | "
                           f"{p['correct_gained']-p['correct_lost']:+d} | {p['false_accept_added']-p['false_accept_removed']:+d} |")
    summary.extend(['','## 注册转换与固定未知','',
        '转换成功要求同一条查询在上轮被拒、本轮注册后又被正确接收。固定未知为从未注册的 10 台设备。末列为其误收率相对上一轮的变化，单位为百分点。','',
        '| 注册数 | 方法 | 注册前拒绝 % | 转换成功 % | 固定未知拒识 % | 固定未知误收变化 |',
        '|---:|---|---:|---:|---:|---:|'])
    for r in allrows:
        if r['n']>6:
            summary.append(f"| {r['n']} | {r['arm']} | {pct(r['before'])} | {pct(r['joint'])} | "
                           f"{pct(r['permanent']['reject'])} | {100*r['fixed_delta']:+.2f} |")
    summary.extend(['','## 训练与预测成本','',
        '每轮独立从头训练。单条耗时是本方法在 N607 单线程 CPU 上用合成探针预热后 10 次的中位数，包含原提名和拒识推理。R88 联测复用原预测，未测组合部署时延。峰值为训练进程内 PyTorch 预留显存。','',
        '| 注册数 | 模型 | 训练秒数 | 峰值 MiB | 状态 MiB | 单条 ms | 星地增强使用次数 |',
        '|---:|---|---:|---:|---:|---:|---:|'])
    for x in costs:
        summary.append(f"| {x['classes']} | {x['method']} | {x['fit_s']:.2f} | {x['peak_mib']:.0f} | "
                       f"{x['state_bytes']/2**20:.2f} | {x['b1_median_ms']:.3f} | {sum(x['sat_exposure'])} |")
    summary.extend(['','## 训练末步诊断','',
        '分类交叉熵为原输入和增强输入两项之和，权重分别为 1 和 0.68。均匀预测参照为 1.68 ln N，N 是当期注册数。末步只描述一个训练批次。两种对比损失的定义和数值尺度各异。','',
        '| 注册数 | 模型 | 第 800 步交叉熵 | 均匀预测交叉熵 | 第 800 步对比损失 |',
        '|---:|---|---:|---:|---:|'])
    for r in resources:
        summary.append(f"| {r['classes']} | {r['method']} | {r['final_ce']:.6f} | "
                       f"{r['uniform_ce']:.6f} | {r['final_contrast']:.6f} |")
    (dst/'tables.md').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    print('VERIFIED',len(rows),'slices, 36 reference slices matched,',len(devices),'device rows,',len(pairs),'paired contrasts')
    print('P0',status['P0'])
    print(summary[5])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ['folder','source','ref']:
        parser.add_argument(key,type=Path)
    report(**vars(parser.parse_args()))
