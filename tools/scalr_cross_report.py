"""Read only completed, aggregate SCALR cross-pool scoring. No estimator imports this file."""
import csv
import itertools
import json
from pathlib import Path
import sys
import numpy as np


LABELS = dict(R42='R42',R13='R13',raw='R88 直通',pagr='仅恢复 PAMF',mean='两路平均',
    dual='R97 双路',direct='R99 直通',transfer='R99 双路',anchor='R99 仅旧估计',
    ac_direct='R100 直通',steer='R100 双路',native='R101 直通',continuity='R101 双路',
    trust_old='R102 初始权重',trust='R102 双路',stack_old='R103 初始系数',
    stack_direct='R103 直通',stack='R103 双路',mem_direct='R104 直通',memory='R104 双路')
BASES = [('pagr','raw'),('transfer','direct'),('steer','ac_direct'),('continuity','native'),
         ('trust','native'),('stack','stack_direct'),('memory','mem_direct'),
         ('transfer','anchor'),('trust','trust_old'),('stack','stack_old'),
         ('memory','stack'),('memory','raw'),('memory','R42'),('memory','R13')]
ROSTER = (6,11,16,26)
FIELDS = ('old','new','H','loss','f1','floor','history','batch','internal','displacement','accuracy')
BINS = ('[0,.7)','[.7,.9)','[.9,.99)','[.99,1]')


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def number(x):
    return float(x) if x!='' else None


def index(rows,keys):
    result = {tuple(r[k] for k in keys):r for r in rows}
    if len(result)!=len(rows):
        raise ValueError('Repeated unit key')
    return result


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs and xs[0] is not None else None


def ci_cluster(deltas):
    """Exact percentile interval under the empirical five-receiver cluster bootstrap."""
    v = np.array(deltas,dtype=float)
    if v.shape!=(5,) or not np.isfinite(v).all():
        raise ValueError('Need five paired receiver effects')
    ix = np.asarray(list(itertools.product(range(5),repeat=5)))
    low,high = np.quantile(v[ix].mean(1),[.025,.975])
    return float(low),float(high)


def table(header,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in
                     [header,['---']+['---:']*(len(header)-1),*rows])


def fmt(x):
    return '—' if x is None else f'{x:.2f}'



def layout(primary):
    if primary == 'memory':
        return LABELS, BASES, 960
    if primary == 'guarded':
        names = dict(LABELS,guard_direct='R107 直通',guard_free='无历史保护',guarded='R107 双路')
        comparisons = BASES + [('guarded',control) for control in
            ('guard_direct','memory','guard_free','raw','R42','R13')]
        return names, comparisons, 1080
    if primary=='background':
        labels,comparisons,_=layout('guarded')
        names = dict(labels,bg_direct='R109 直通',bg_initial='原六类作参照',bg_release='放开末级保护',
                     bg_no_return='关闭旧类纠回',bg_local='只加子带校正',bg_joint='只加联合校正',background='R109 双路')
        comparisons = comparisons + [('background',control) for control in
            ('bg_direct','guarded','memory','raw','bg_initial','bg_no_return','bg_release','bg_local','bg_joint','R42','R13')]
        return names, comparisons, 1520
    if primary=='spectral_domain':
        labels,comparisons,_=layout('background')
        names = dict(labels,sd_direct='R112 直通',sd_initial='只用原六类白化',sd_uniform='各子带等权',
                     sd_calibration='仅更新校正证据',sd_order='仅新增重排',sd_guard='重排保护历史',
                     spectral_domain='R112 双路')
        comparisons = comparisons + [('spectral_domain',control) for control in (
            'sd_direct','background','guarded','raw','sd_initial','sd_calibration','sd_order','sd_guard','sd_uniform','R42','R13')]
        return names, comparisons, 1960
    if primary=='prefix_evidence':
        labels,comparisons,_=layout('spectral_domain')
        names=dict(labels,pe_direct='R114 直通',pe_initial='仅最初六类',pe_history='仅历史新增',
                    pe_no_prior='去前缀提名',pe_narrow='较窄历史范围',pe_wide='较宽历史范围',
                    prefix_evidence='R114 双路')
        comparisons = comparisons + [('prefix_evidence',control) for control in (
            'pe_direct','spectral_domain','background','guarded','raw','pe_initial','pe_history',
            'pe_no_prior','pe_narrow','pe_wide','R42','R13')]
        return names,comparisons,2240
    if primary=='originals':
        labels,comparisons,_=layout('prefix_evidence')
        names=dict(labels,orig_direct='R117 直通',orig_inside='仅旧类重排',orig_only='仅窄幅纠回',
                   orig_wide='较宽纠回',orig_single='单证据判名',orig_band='只用子带',originals='R117 双路')
        comparisons = comparisons + [('originals',control) for control in (
            'orig_direct','prefix_evidence','spectral_domain','background','guarded','raw',
            'orig_inside','orig_only','orig_wide','orig_single','orig_band','R42','R13')]
        return names,comparisons,2520
    raise ValueError('Unknown confirmation panel')


def summarize(folder):
    root = folder/'results'
    status = json.loads((root/'verdict.json').read_text(encoding='utf8'))
    names,comparisons,expected = layout(status['candidate'])
    if (status['status'],status['rows'],status['open_rows'],status['gate'])!=('SCORED',expected,0,'disabled'):
        raise ValueError('Incomplete or mismatched closed panel')
    units,ret,coh,donors,costs = [read(root/(f+'.csv')) for f in
                                 ('units','retained','coherence','donors','costs')]
    table_index = index(units,('pool','rx','arm','classes'))
    if len(table_index)!=expected or len(costs)!=40 or any(r['scope']!='closed' for r in units):
        raise ValueError('Wrong unit count')
    def unit(pool,rx,arm,n=26):
        return table_index[pool,rx,arm,str(n)]
    pairs = sorted({(r['pool'],r['rx']) for r in units})
    rx_list = sorted({rx for _,rx in pairs})
    if len(rx_list)!=5 or pairs!=list(itertools.product(['P02','P03'],rx_list)):
        raise ValueError('Missing pool or receiver')
    def selection(pool):
        return [(p,r) for p,r in pairs if pool=='both' or p==pool]
    public = []
    for (pool,rx),n in itertools.product(pairs,ROSTER):
        count = int(unit(pool,rx,'raw',n)['count'])
        for arm in names:
            r = unit(pool,rx,arm,n)
            if int(r['count'])!=count or (n==26 and
                  abs(float(r['internal'])+float(r['displacement'])-float(r['loss']))>1.e-7):
                raise ValueError('Wrong denominator or loss decomposition')
            public.append(dict(pool=pool,rx=rx,classes=n,arm=arm,count=count,correct=int(r['correct']),
                               **{k:number(r[k]) for k in FIELDS}))
    p0 = []
    for pool,rx in pairs:
        for a in names:
            r = unit(pool,rx,a)
            d42,d13 = [float(r['H'])-float(unit(pool,rx,c)['H']) for c in ('R42','R13')]
            batch = min(float(unit(pool,rx,a,n)['batch'])-float(unit(pool,rx,'R13',n)['batch'])
                        for n in ROSTER[1:])
            rows = [v for v in ret if (v['pool'],v['rx'],v['arm'])==(pool,rx,a)]
            for v in rows:
                if int(v['previous_correct'])!=sum(int(v[k]) for k in ('kept','to_batch','other_loss')):
                    raise ValueError('Transition ledger differs')
            old,hist = [min(float(v['retention']) for v in rows if v['group']==role and v['retention'])
                        for role in ('old','history')]
            loss = float(r['loss'])
            flags = dict(H42=d42>=1,H13=d13>0,batch=batch>=-.5,loss=loss<=8,old=old>=95,history=hist>=90)
            p0.append(dict(pool=pool,rx=rx,arm=a,h42=d42,h13=d13,batch_min=batch,loss=loss,
                           initial_min=old,history_min=hist,P0=all(flags.values()),
                           misses=','.join(k for k,v in flags.items() if not v)))
    totals = []
    impacts = []
    for pool in ('both','P02','P03'):
        selected = selection(pool)
        for arm,n in itertools.product(names,ROSTER):
            sub = [unit(p,rx,arm,n) for p,rx in selected]
            metrics = {k:mean(number(v[k]) for v in sub) for k in FIELDS}
            totals.append(dict(pool=pool,classes=n,arm=arm,name=names[arm],**metrics,
                               correct=sum(int(v['correct']) for v in sub),count=sum(int(v['count']) for v in sub)))
        for arm,control in comparisons:
            for metric in ('old','new','H','f1','loss','history','batch','floor'):
                deltas = {(p,rx):float(unit(p,rx,arm)[metric])-float(unit(p,rx,control)[metric])
                          for p,rx in selected}
                cluster = [mean(v for (_,r),v in deltas.items() if r==rx) for rx in rx_list]
                low,high = ci_cluster(cluster)
                impacts.append(dict(pool=pool,arm=arm,control=control,metric=metric,delta=mean(cluster),
                    low=low,high=high,rx_positive=sum(v>0 for v in cluster),unit_positive=sum(v>0 for v in deltas.values()),
                    net=sum(int(unit(p,rx,arm)['correct'])-int(unit(p,rx,control)['correct']) for p,rx in selected)))
    by_band = []
    paired = [v for v in comparisons[:7] if v[0]!='steer']
    if status['candidate'] in ('guarded','background','spectral_domain','prefix_evidence','originals'):
        paired.append(('guarded','guard_direct'))
    if status['candidate'] in ('background','spectral_domain','prefix_evidence','originals'):
        paired.append(('background','bg_direct'))
    if status['candidate'] in ('spectral_domain','prefix_evidence','originals'):
        paired.append(('spectral_domain','sd_direct'))
    if status['candidate'] in ('prefix_evidence','originals'):
        paired.append(('prefix_evidence','pe_direct'))
    if status['candidate']=='originals':
        paired.append(('originals','orig_direct'))
    for (a,b),n in itertools.product(paired,ROSTER):
        rows = [r for r in coh if r['arm']==a and r['baseline']==b and r['classes']==str(n)]
        if not rows:
            raise ValueError('Missing coherence comparison')
        for role in ('all','old','new','batch','history'):
            if n==6 and role not in ('all','old') or n==11 and role=='history':
                continue
            for band in BINS:
                take = [r for r in rows if r['group']==role and r['coherence']==band]
                sums = {k:sum(int(r[k]) for r in take) for k in
                        ('count','base_correct','paired_correct','wins','losses','net')}
                if sums['net']!=sums['wins']-sums['losses'] or sums['net']!=sums['paired_correct']-sums['base_correct']:
                    raise ValueError('Unpaired band accounting')
                by_band.append(dict(arm=a,baseline=b,classes=n,role=role,band=band,**sums))
        full = [r for r in by_band if r['arm']==a and r['classes']==n and r['role']=='all']
        if (sum(r['count'] for r in full)!=sum(int(unit(p,rx,a,n)['count']) for p,rx in pairs)
                or sum(r['net'] for r in full)!=sum(int(unit(p,rx,a,n)['correct'])-
                            int(unit(p,rx,b,n)['correct']) for p,rx in pairs)):
            raise ValueError('Coherence does not reproduce full-panel result')
    # Recalculate donor changes before summarizing.
    lookup = index(donors,('pool','rx','arm','classes'))
    transfer = []
    for (p,rx),n in itertools.product(pairs,ROSTER[1:]):
        before,after = (lookup[p,rx,a,str(n)] for a in ('before','after'))
        row = dict(pool=p,rx=rx,classes=n,**{k:float(after[k])-float(before[k]) for k in ('old','batch')})
        if status['candidate'] in ('background','spectral_domain','prefix_evidence','originals'):
            a,b=(lookup[p,rx,t,str(n)] for t in ('bg_before','bg_after'))
            row.update({'bg_'+k:float(b[k])-float(a[k]) for k in ('old','batch')})
        if status['candidate'] in ('spectral_domain','prefix_evidence','originals'):
            a,b=(lookup[p,rx,t,str(n)] for t in ('sd_before','sd_after'))
            row.update({'sd_'+k:float(b[k])-float(a[k]) for k in ('old','batch')})
        transfer.append(row)
    return dict(units=public,p0=p0,totals=totals,impacts=impacts,coherence=by_band,donors=transfer)

def describe(folder,data):
    primary = json.loads((folder/'results/verdict.json').read_text(encoding='utf8'))['candidate']
    names,comparisons,_ = layout(primary)
    version = names[primary].split()[0]
    totals = {(r['pool'],r['arm'],r['classes']):r for r in data['totals']}
    impacts = {(r['arm'],r['control'],r['metric']):r for r in data['impacts'] if r['pool']=='both'}
    p0 = [r for r in data['p0'] if r['arm']==primary]
    text = ['## 独立闭集确认','',
        '[交互对照](comparison.html) · [汇总](totals.csv) · [逐单元验收](p0.csv) · [配对区间](impacts.csv) · [同包恢复分层](coherence.csv) · [留出设备](donors.csv)','',
        '每个物理池内按设备计算宏召回。先计算每台接收机自己的新旧类调和均值 H，再平均十个单元。准确条数按物理记录直接相加。各列均为百分数，损失、变化和差值用百分点。','',
        table(['注册数','池','原六类','累计新增','H','宏 F1','原六类损失','历史新增','本批','正确 / 总数'],
            [[n,('两池' if pool=='both' else pool),*[fmt(v[k]) for k in ('old','new','H','f1','loss','history','batch')],
              f"{v['correct']} / {v['count']}"] for n in ROSTER for pool in ('both','P02','P03')
             for v in [totals[pool,primary,n]]]),'',
        '### 末轮对照','',
        table(['方法','原六类','累计新增','H','宏 F1','最低类均值','损失','原六类内部','跨组挤出','P0 通过单元','正确数'],
            [[names[arm],*[fmt(r[k]) for k in ('old','new','H','f1','floor','loss','internal','displacement')],
              f"{sum(v['P0'] for v in data['p0'] if v['arm']==arm)}/10",r['correct']]
             for arm in names for r in [totals['both',arm,26]]]),'',
        '### PAGR 与同法直通的效果','',
        '每行都是前者减后者。同一模型种子和恢复器贯穿确认组。配对区间以接收机为重采样单位，每次带入该机两个池。五台接收机有放回抽取五次，枚举 3125 种次序的 2.5% 和 97.5% 分位数。区间描述这五台接收机的敏感性，跨新设备、其他种子及 LoRa 的表现另需确认。','',
        table(['方法减对照','原六类','新增','H','H 配对区间','本批','历史新增','H 上升接收机','正确净增'],
              [[names[a]+' − '+names[b],*[fmt(impacts[a,b,k]['delta']) for k in ('old','new','H')],
                f"{v['low']:+.2f} 至 {v['high']:+.2f}",fmt(impacts[a,b,'batch']['delta']),
                fmt(impacts[a,b,'history']['delta']),f"{v['rx_positive']}/5",v['net']]
                for a,b in comparisons for v in [impacts[a,b,'H']]]),'',
        f'### {version} 的逐单元验收','',
        'H42 和 H13 分别为末轮相对 R42、R13 的 H 差。本批下限为三次扩库时相对 R13 的最小差。两项保持均取该组有上一轮正确记录时的最小值。','',
        table(['物理池','接收机','H42','H13','本批下限','旧类损失','旧类保持','历史保持','判定或未达项'],
            [[r['pool'],r['rx'],*[fmt(r[k]) for k in ('h42','h13','batch_min','loss','initial_min','history_min')],
              '通过' if r['P0'] else '、'.join(dict(H42='H42',H13='H13',batch='本批',loss='损失',
              old='原六类保持',history='历史保持')[t] for t in r['misses'].split(','))] for r in p0]),'',
        '### 共享域信息与恢复分层','',
        'R99 交替排除原六类中的三类作为检验组，其他三类单独估计、再与新增支持联合估计。完整分类拟合保留相同注册名单。表中为辅助读出变化，完整方法中同一机制的增量见 R99 双路与 R99 仅旧估计的配对比较。','',
        table(['注册数','留出旧类变化','本批变化','旧类改善单元'],
            [[n,fmt(mean(r['old'] for r in rows)),fmt(mean(r['batch'] for r in rows)),
              f"{sum(r['old']>0 for r in rows)}/10"] for n in ROSTER[1:]
                for rows in [[r for r in data['donors'] if r['classes']==n]]]),'',
        *(['R109 另看异类参照名单。每个待测旧设备保留自身注册支持，轮流从供其他设备作参照的名单中排除。其余三类单独作参照与加入新增设备的变化单独统计。前序 R99 的域度量和完整候选保持相同。','',
           table(['注册数','背景校准留出旧类变化','本批变化','本批改善单元'],
              [[n,fmt(mean(r['bg_old'] for r in rows)),fmt(mean(r['bg_batch'] for r in rows)),
               f"{sum(r['bg_batch']>0 for r in rows)}/10"] for n in ROSTER[1:]
                 for rows in [[r for r in data['donors'] if r['classes']==n]]]),''] if primary in ('background','spectral_domain','prefix_evidence','originals') else []),
        *(['R112 单独改变各子带复数二阶矩和可靠性权重的估计名单。同一组排除规则下，下游分类和异类参照保持原名单。','',
           table(['注册数','局部白化留出旧类变化','本批变化','本批改善单元'],
              [[n,fmt(mean(r['sd_old'] for r in rows)),fmt(mean(r['sd_batch'] for r in rows)),
               f"{sum(r['sd_batch']>0 for r in rows)}/10"] for n in ROSTER[1:]
                 for rows in [[r for r in data['donors'] if r['classes']==n]]]),''] if primary in ('spectral_domain','prefix_evidence','originals') else []),
        f'ρ 为原始与恢复波形的归一化复相关幅值。ρ 越低，两波形变化越大。分层只用于诊断。表中以相同物理记录上的 {version} 双路和 {version} 直通作比较，正确净增率的分母为相应分层的物理记录总数。','',
        table(['类别组','ρ 区间','记录数','直通正确','双路正确','纠正','误伤','净增','净增率'],
            [[dict(all='全部',old='原六类',new='累计新增')[r['role']],r['band'],
              *[r[k] for k in ('count','base_correct','paired_correct','wins','losses','net')],
              fmt(100*r['net']/r['count'] if r['count'] else None)] for r in data['coherence']
             if r['classes']==26 and r['arm']==primary and r['role'] in ('all','old','new')]),'',
        '### 证据与开销','',
        '[设备](results/devices.csv) · [日期和场景](results/slices.csv) · [逐组净改判](results/pairs.csv) · [相邻保持](results/retained.csv) · [实测成本](results/costs.csv) · [完整单元](results/units.csv) · [分层明细](results/coherence.csv) · [评分结果](results/verdict.json)','']
    costs = [r for r in read(folder/'results/costs.csv') if r['classes']=='26']
    if primary in ('guarded','background','spectral_domain','prefix_evidence','originals'):
        v = {k:mean(float(r[k]) for r in costs) for k in
             ('load_s','fit_s','state_bytes','one_s','peak_mib','query_s_shared','decision_s')}
        used,switched,total = [sum(int(r[k]) for r in costs) for k in ('rescored','switches','count')]
        if primary=='originals':
            renamed,returned = [sum(int(r[k]) for r in costs) for k in ('renamed_original','restored_original')]
            if renamed+returned!=switched:
                raise ValueError('Unmatched original changes')
            text.append(f"末轮 {total:,} 条，重算同条支持的联合证据 {used:,} 条。相对 R114，共改判 {switched:,} 条。其中 {renamed:,} 条属于原六类内部改判，{returned:,} 条从新增返回原六类。按最终全类首选统计，各项均包括纠正、误伤与错名转移。")
        elif primary=='prefix_evidence':
            first,prior,changed=[sum(int(r[k]) for r in costs) for k in ('review_old','review_history','switched_prior')]
            text.append(f"末轮 {total:,} 条记录中，{used:,} 条需要重新提取前缀特征（{100*used/total:.2f}%），包括同法直通和宽范围对照。原六类复核 {first:,} 次，历史新增复核 {prior:,} 次，可能重叠。R114 相对 R112 共换名 {changed:,} 条。")
        elif primary in ('background','spectral_domain'):
            returned=sum(int(r['returned']) for r in costs)
            text.append(f"末轮共 {total:,} 条，本层复算 {used:,} 条。相对 R104 有 {switched:,} 条改判，含 {returned:,} 条从新增转回原六类，原有旧类首选全部保持。换名数包含纠正、误伤和错名之间的转移。")
        else:
            text.append(f"末轮共 {total:,} 条，{used:,} 条需要重算原始分数，{switched:,} 条改变全类首选。重排保留新旧组别，重算包含匹配直通与两路的并集。")
        if primary=='prefix_evidence':
            text.append(f"十个单元末轮平均，读取前缀状态 {v['load_s']:.3f} 秒，重建附加状态 {v['fit_s']:.3f} 秒，增量文件 {v['state_bytes']:.0f} 字节。R113 全局前端复用，判别和条件补算 {v['decision_s']:.1f} 秒。完整单包判别抽查 {1000*v['one_s']:.1f} 毫秒，优先选择改判包，不含外部特征提取与拒识。此抽查不代表全体时延。")
        else:
            text.append(f"末轮十个单元的均值，读取同前缀原状态 {v['load_s']:.3f} 秒，附加注册 {v['fit_s']:.4f} 秒，新增状态 {v['state_bytes']:.0f} 字节。单包完整判别抽查 {1000*v['one_s']:.1f} 毫秒，不含特征前端与载入，优先检查发生换名的第一包。共享前端 {v['query_s_shared']:.1f} 秒，26 类重算和一致性检查 {v['decision_s']:.1f} 秒。GPU 框架峰值预留均值 {v['peak_mib']:.1f} MiB。原注册和前端的总成本另见 R105。")
    else:
        v = {k:mean(float(r[k]) for r in costs) for k in
             ('feature_s','parent_s','fit_s','state_bytes','one_s','peak_mib','query_s_shared','decision_s')}
        text.append(f"末轮十个单元的均值，支持提取 {v['feature_s']:.3f} 秒，双路 R88 注册 {v['parent_s']:.3f} 秒，后续度量、校准及分类器拟合 {v['fit_s']:.3f} 秒。累计状态 {v['state_bytes']/2**20:.2f} MiB，已提取特征后的首包预测参考 {1000*v['one_s']:.1f} 毫秒，排除前端、文件加载和 OSR。历史复核只在近分条件成立时额外计算。查询共享前端 {v['query_s_shared']:.1f} 秒，26 类全部对照判别和一致性核对 {v['decision_s']:.1f} 秒。每行 GPU 框架峰值预留均值 {v['peak_mib']:.1f} MiB，不含其他作业和进程级上下文。")
    if primary=='spectral_domain':
        text.append('R112 复用了同记录 R110 的原始 R104 分数。增量文件用于重建，随前缀更新。26 类的主频带变换、权重、投影支持、均值和标准差约占 0.66 MiB。其他变换用于消融。')
    text.append('第二个种子只用于独立的冻结 PAMF。两池均换过物理记录、接收机、注册情境和识别器种子，开发与确认之间的差别不可单独归因于其中一个因素。')
    return '\n'.join(text)


def main(folder):
    data = summarize(folder)
    primary = json.loads((folder/'results/verdict.json').read_text(encoding='utf8'))['candidate']
    names,comparisons,_ = layout(primary)
    for key,rows in data.items():
        save(folder/(key+'.csv'),rows)
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    payload = json.dumps(dict(names=names,primary=primary,baseline=dict((a,b) for a,b in comparisons if b in ('mem_direct','guard_direct','bg_direct','sd_direct','pe_direct','orig_direct'))[primary],**data),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    with (folder/'comparison.html').open('x',encoding='utf8') as f:
        f.write(template.replace('__DATA__',payload))
    print(describe(folder,data))


if __name__=='__main__':
    main(Path(sys.argv[1]))
