"""Aggregate a completed PAGR verifier replay. The application is entirely offline."""
import csv
import json
from pathlib import Path
import sys


LABELS = dict(raw='R88 直通',mem_direct='R104 直通',memory='R104 双路',guard_direct='R107 直通',
    guarded='R107 双路',bg_direct='R109 直通',background='R109 双路',
    raw_guarded='R88 与 R107 都通过',raw_background='R88 与 R109 都通过',
    guarded_background='R107 与 R109 都通过',choose_score='按核验分换名',
    choose_both='两种证据都同意才换名',choose_either='一种证据同意即可换名',strict_choice='换名后再核验 R88')
NEW = dict(sd_direct='R112 直通',spectral_domain='R112 双路',pe_direct='R114 直通',
           prefix_evidence='R114 双路',raw_spectral='R88 与 R112 都通过',
           raw_prefix='R88 与 R114 都通过',match_prefix='R114 两路都通过',
           route_agreement='同名用 R114，分歧用 R107',route_strict='共识提名始终加验 R88',
           route_selective='分歧时加验 R88',route_held='共识换名，保留 R107 接收集合')
ROSTER=dict(orig_direct='R117 直通',originals='R117 双路',roster_selective='选择加验后复核',
            roster_strict='严格加验后复核',roster_agreement='共识后复核',roster_prefix='只复核 R114',
            roster_latest='只复核 R117',roster_inside='只复核旧类内部',roster_raw='R88 接收后复核',
            roster_raw_direct='R88 接收后只加直通',roster_raw_paired='R88 接收后只加双路')
ANCHORS={"roster_selective":"route_selective","roster_strict":"route_strict","roster_agreement":"route_agreement","roster_prefix":"route_selective","roster_latest":"route_selective","roster_inside":"route_selective","roster_raw":"raw","roster_raw_direct":"raw","roster_raw_paired":"raw"}
VERIFIERS=('R182','R204','R213','R214')
ORDER=(6,11,16,26)


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return [dict((k,v if k in ('verifier','arm','control','group') else float(v)) for k,v in r.items())
                for r in csv.DictReader(f)]


def cache_sections(times,block):
    headers=['类别','缓存 MiB','原分类 P50','缓存分类 P50','配对合计 P50','实际合计 P50',
             '配对合计 P95','实际合计 P95','更快的包数']
    measured=[]
    for n in ORDER:
        t=times[str(n)]
        if t['cache_bytes']<=0 or t['reference']!='R123' or not 0<=t['faster_packets']<=1728:
            raise ValueError('Missing support cache comparison')
        ref=t['reference_total']
        if abs(sum(t[k]['mean_ms'] for k in ('frontend','legacy','verify'))-ref['mean_ms'])>1.e-6:
            raise ValueError('Unpaired reference timing')
        measured.append([n,f"{t['cache_bytes']/2**20:.2f}",
            *[f'{t[key][stat]:.2f}' for stat,a,b in [('p50_ms','legacy','classify'),
               ('p50_ms','reference_total','total'),('p95_ms','reference_total','total')] for key in (a,b)],
            t['faster_packets']])
    return [block('支持投影的成本与收益（ms）',headers,measured,
          '交替运行原分类器和缓存版。配对合计把同包的原分类耗时与共用前端、核验耗时相加。实际合计使用缓存分类。每期 1,728 次，缓存只统计固定登记投影的数组大小。')]


def phase_sections(times,block):
    latency=[]
    checks=[]
    shared=times['26']['phase_batch']
    for n in ORDER:
        t=times[str(n)]
        p=t['phase_batch']
        if (p['count']!=1728 or not 0<=p['faster_packets']<=1728
            or not all(0<=p[k]<float('inf') for k in ('max_scatter','max_verifier'))):
            raise ValueError('Missing paired PAMF comparison')
        for k in ('count','recovery','serial','packed','faster_packets','max_scatter','max_verifier'):
            if p[k]!=shared[k]:
                raise ValueError('The four stages must share the same packet extraction')
        comparisons=[
            (p['serial_front'],[p['serial'],p['recovery']]),
            (t['frontend'],[p['packed'],p['recovery']]),
            (p['serial_total'],[p['serial_front'],t['classify'],t['verify']])]
        if any(abs(total['mean_ms']-sum(x['mean_ms'] for x in parts))>1.e-6 for total,parts in comparisons):
            raise ValueError('Serial and merged times must use matched packets')
        before=p['serial_total']
        after=t['total']
        latency.append([n,*[f"{x['p50_ms']:.2f}" for x in (p['serial_front'],t['frontend'],before,after)],
            f"{100*(1-after['p50_ms']/before['p50_ms']):+.1f}%",
            *[f"{x['p95_ms']:.2f}" for x in (before,after)]])
    checks.append([shared['count'],*[f"{shared[k]['p50_ms']:.2f}" for k in ('recovery','serial','packed')],
        shared['faster_packets'],f"{shared['max_scatter']:.3g}",f"{shared['max_verifier']:.3g}"])
    return [
        block('单包两路相位合并（ms）',['包数','PAGR P50','分开读出 P50','合并读出 P50','合并更快','分类特征最大偏差','核验特征最大偏差'],checks,
          '每包恢复一次。原始与恢复各 8 个相位，原流程分别提取两路相位集合，合并后一次调用 PAMF 完成两路读出。读出包含投影和核验特征准备，单独列出共用的 PAGR 耗时。偏差按特征差的范数除以原特征范数和 1 中的较大值计算。'),
        block('相同录波下的前端与整条链路（ms）',['类数','分开前端 P50','合并前端 P50','分开合计 P50','合并合计 P50','合计降幅','分开合计 P95','合并合计 P95'],latency,
          '前端含 PAGR。逐包交替两种读出顺序。两种合计共用该包实测的 PAGR、缓存分类和核验耗时，只替换读出耗时。各阶段复用相同的 1,728 次前端配对。')]


def separation_sections(folder,labels,block):
    def compare(info,tag):
        if info['count']!=sum(int(info[k]) for k in ('top1','same_group_error','cross_error')):
            raise ValueError('Wrong competition groups')
        if not (0<=info['top1']<=info['top2']<=info['top5']<=info['count']):
            raise ValueError('Wrong true-class rank distribution')
        return [tag,*[int(info[k]) for k in ('count','top1','top2','top5','same_group_error','cross_error')],
                f"{info['truth_gap']:+.3f}"]
    with (folder/'results/separation.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    lookup={(int(r['classes']),r['arm'],r['group']):
            {k:float(v) if v else None for k,v in r.items() if k not in ('arm','group')} for r in rows}
    if len(rows)!=45 or len(lookup)!=len(rows):
        raise ValueError('Check the score geometry matrix')
    ranks=[]
    gap=[]
    for n in ORDER:
        for arm in ('raw','orig_direct','originals'):
            h=lookup[n,arm,'known']
            u=lookup[n,arm,'unknown']
            if h['count']!=48*n or int(u['count']+h['count'])!=1728:
                raise ValueError('Unexpected class counts')
            gap.append([n,labels[arm],f"{h['median_gap']:.3f}",f"{u['median_gap']:.3f}",
                        f"{h['gap_auc']:.2f}",f"{h['correct_auc']:.2f}"])
            for key,title in [('known','已知'),('old','原六类'),('new','累计新增')]:
                if n==6 and key=='new':
                    continue
                detail=compare(lookup[n,arm,key],title)
                if n==26:
                    ranks.append([labels[arm],*detail])
    return [
        block('26 类时正确名称排在哪里',['分类器','分组','条数','第一','前二','前五','组内错误','跨组错误','真类分差'],ranks,
          '在开启拒识前排序。原六类和累计新增各为一组。真类分差是正确名称与最强错误名称的分数差除以本包所有类别分数的标准差，再在组内取中位数。'),
        block('首选分差能区分哪些样本',['类别','分类器','已知中位数','未知中位数','已知对未知 AUROC %','已知正确对错误 AUROC %'],gap,
          '首选分差为最高分与第二高分之差除以本包类别分数标准差。按较大分差指向已知或判对来计算 AUROC。50% 表示无排序区分力。该分差不参与本轮是否接收的判定。')]


def live_report(folder,html,table,readout,gates,labels,changes):
    """Verify live timing and compare every paired endpoint with the frozen batch baseline."""
    done=json.loads((folder/'complete.json').read_text(encoding='utf8'))
    times=json.loads((folder/'timing.json').read_text(encoding='utf8'))
    batch=read(folder/'results/batch_check.csv')
    delayed='R243' in gates
    cached=times['26'].get('reference')=='R123'
    packed='phase_batch' in times['26']
    reference='R124 单包' if packed else 'R123 单包' if cached else 'R122 批处理'
    shortcut='R124 对照' if packed else 'R123 对照' if cached else '批处理对照'
    if delayed:
        reference='R138 全量回放'
        shortcut='R138 逐条对照'
    if done['status']!='BLIND' or not done['b1'] or done['packets']!=1728 or done['truth_read'] or done['query_fit']:
        raise ValueError('Wrong single-packet evaluation')
    if len(batch)!=len(readout) or {(r['verifier'],r['classes'],r['arm']) for r in batch}!=set(readout):
        raise ValueError('Incomplete comparison')
    for r in batch:
        if not (r['count']==1728 and 0<=r['accepted_name_changes']<=r['name_changes']<=1728
                and 0<=r['accept_changes']<=1728 and r['same_name_max_difference']>=0):
            raise ValueError('Bad offline comparison')
    latency=[]
    sample=[]
    for n in ORDER:
        t=times[str(n)]
        if delayed:
            fields=('frontend','classify','verify','adjust','nominate')
            if (t['probe_error']>=1.e-7 or t['bias_bytes']!=5*(n-6)*7*8 or
                    abs(sum(t[v]['mean_ms'] for v in fields)-t['total']['mean_ms'])>1.e-6):
                raise ValueError('R243 packet or timing mismatch')
            latency.append([n,*[f"{t[k]['p50_ms']:.3f}" for k in (*fields,'total')],
                            f"{t['total']['p95_ms']:.3f}",f"{t['total']['mean_ms']:.3f}"])
            sample.append([n,f"{t['cache_bytes']/2**20:.2f}",t['bias_bytes'],f"{t['load_s']:.2f}",
                           f"{t['probe_error']:.3g}"])
            continue
        if t['paired_count']!=(1728 if cached else 55) or t['fields']!=47 or min(t['early'],t['history'],t['reviewed'])<0:
            raise ValueError('Unexpected single-packet timing sample')
        if abs(sum(t[v]['mean_ms'] for v in ('frontend','classify','verify'))-t['total']['mean_ms'])>1.e-6:
            raise ValueError('Timing means do not sum')
        latency.append([n,*[f"{t[k]['p50_ms']:.2f}" for k in ('frontend','classify','verify','total')],
                        f"{t['total']['p95_ms']:.2f}",f"{t['total']['mean_ms']:.2f}"])
        a,b=(t[k]['p50_ms'] for k in ('legacy','paired_fast'))
        sample.append([n,t['paired_count'],f"{a:.2f}",f"{b:.2f}",f"{a/b:.2f}",f"{t['max_error']:.3g}"])
    def block(title,header,rows,note):
        from html import escape
        def row(cells,tag='td'):
            return '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in cells)+'</tr>'
        element=('<section style="margin-top:14px"><h2>'+title+'</h2><div class="scroll"><table><thead>'+
                 row(header,'th')+'</thead><tbody>'+''.join(map(row,rows))+'</tbody></table></div>'+
                 '<p class="note">'+note+'</p></section>')
        return element,'\n\n'.join(['### '+title,table(header,rows),note])
    matched=[]
    for tag in gates:
        for n in ORDER:
            items=[r for r in batch if r['verifier']==tag and r['classes']==n]
            values=[int(sum(r[k] for r in items)) for k in ('name_changes','accept_changes','accepted_name_changes')]
            maximum=max(r['same_name_max_difference'] for r in items)
            matched.append([tag,n,f'{len(items)*1728:,}',*values,f'{maximum:.3g}'])
    blocks=[
        block('单包实测时延（ms）',['类别','前端 P50','分类 P50','核验 P50','合计 P50','合计 P95','合计均值'],latency,
          'N607 同期有其他任务。每期 1,728 条，各包先加总前端、分类和核验，再取分位数。包含两种核验和七种交接，共用原始与恢复表示。未计入状态加载、磁盘读写、参考对比或评分。'),
        block('相同输入的分类耗时对照',['类别','抽查数','原版 P50（ms）','共享计算 P50（ms）','中位数之比','最大数值差'],sample,
          '逐包交替对比 R123 和缓存版的全部 47 个输出字段，两者使用相同的前端特征，只计分类。' if cached else
          '每 32 条的第一条及末条各一次，核对全部 47 个输出字段。原版和共享计算使用相同的前端特征，只计分类。'),
        block('逐条与 '+reference+('结果比较' if packed or cached else '比较'),['核验器','类别','决策次数','提名不同','接收不同','都接收且异名','同名分数最大差'],matched,
          '每个核验器、每个阶段有 7 个方案，共用 1,728 条录波。提名不同包括最后被拒的结果。次数跨方案重复计算，不代表独立样本数。')]
    if delayed:
        blocks[:2]=[
            block('单包时延（ms）',['在册','前端 P50','分类 P50','R220 P50','追加校正 P50','交接 P50','合计 P50','合计 P95','合计均值'],latency,
                  '每期 1,728 个单包。合计包含一次 PAGR、两路合并 PAMF、分类、R220 基础分、R243 附加校正及两个验证器的七种交接。先按包求和再取分位数。N607 同期有其他任务。'),
            block('登记状态与无查询核对',['在册','支持投影 MiB','到达统计字节','加载秒数','对完整公式最大差'],sample,
                  '校正项复用当前包逐期计算的原始分数。到达统计只保存新增设备获批时的校准量，不含基础模型和分类器。无查询探针按原版六项证据复算。')]
    if cached:
        blocks.extend(cache_sections(times,block))
    if packed:
        blocks.extend(phase_sections(times,block))
    if cached or packed:
        blocks.extend(separation_sections(folder,labels,block))
        html=html.replace('批处理对照',shortcut).replace(
            '<footer>','<footer><a href="results/separation.csv">类间分差与排名</a>')
    title='SCALR R128 · 单包相位合并' if packed else 'SCALR R124 · 固定支持投影' if cached else 'SCALR R123 · 单包实测'
    if delayed:
        title='SCALR R139 · 单包分类与增量核验'
    page=html.replace('SCALR R111',title).replace("gates,'R214'","gates,'R243'" if delayed else "gates,'R220'")
    page=page.replace('每期 1,728 条同包观测，按原阈值 0 逐名核验。各版本均使用 PAGR 主项。',
                      '每条从同一段 256 点 IQ 开始，经过 PAGR、PAMF、SCALR 和拒识。切换核验器与提名方案，比较已知和未知。')
    page=page.replace('<footer>',''.join(b[0] for b in blocks)+'<footer>').replace(
        '<div class="foot">','<div class="foot"><a href="timing.json">计时</a><a href="results/batch_check.csv">'+shortcut+'</a>')
    parts=['## 单包联测','每阶段重复使用相同的 1,728 条、每身份 48 条。末轮已知 1,248 条、未知 480 条。双名通过换名按每个门限的实际提名计算 OSCR。所有方案在门限 0 决定是否接收。',
           table(['核验器','26 类方案','已知接对','错名接收','未知误收','接对率 %','拒识率 %','OSCR %','净接对','增误收','减误收'],
                 [[g,labels[k],*[int(r[f]) for f in ('true_accept','wrong_accept','false_accept')],
                   *[f'{r[f]:.2f}' for f in ('A','R','OSCR')],int(d['gain']-d['lost']),int(d['fa_added']),int(d['fa_removed'])]
                  for g in gates for k in labels for r,d in [(readout[g,26,k],changes[g,26,k,'raw'])]]),
           '后三列相对相同核验器下的 R88 直通提名。严格核验要求共识名与原提名同时通过，选择加验只在 R114 两路分歧时要求同时通过。',
           '### 保留 R88 接收时逐期换名的收益',
           table(['核验器','类别','已知接对','纠正','误伤','净接对','未知误收','成员变化'],
                 [[g,n,int(r['true_accept']),int(d['gain']),int(d['lost']),int(d['gain']-d['lost']),
                   int(r['false_accept']),int(d['changed_known']+d['changed_unknown'])]
                  for g in gates for n in ORDER for r,d in [(readout[g,n,'hold_consensus'],changes[g,n,'hold_consensus','raw'])]]),
           *[b[1] for b in blocks]]
    with (folder/'comparison.html').open('x',encoding='utf8') as f:
        f.write(page)
    return '\n\n'.join(parts)


ROBUST_LABELS=dict(raw='R88 直通',orig_direct='R117 直通',originals='R117 双路',route_agreement='R116 共识提名',
    route_strict='R116 双名严格通过',route_selective='R116 分歧时加验',hold_consensus='R122 保留接收，共识换名',
    hold_paired='保留接收，R117 双路换名',hold_direct='保留接收，R117 直通换名',
    dominant='双路最低增益提名',regret='最小化两路最大分差',average='标准分平均提名',
    hold_dominant='R138 保留接收，双路均占优',hold_regret='保留接收，最小化最大分差',
    hold_average='保留接收，标准分均值',strict_dominant='R138 双名严格通过')


def robust_report(folder,html,table,result,gates,changes,trace):
    page=(html.replace('SCALR R111','SCALR R138').replace("gates,'R214'","gates,'R220'")
          .replace("all,all.includes('hold_consensus')?","all,all.includes('hold_dominant')?'hold_dominant':all.includes('hold_consensus')?")
          .replace("data.controls,'raw'","data.controls,'hold_consensus'")
          .replace('同一批信号反复评估','R220 是 R215 的另一实现。同一批信号反复评估')
          .replace('</style>','#bars{max-height:370px;overflow:auto}</style>'))
    with (folder/'comparison.html').open('x',encoding='utf8') as f:
        f.write(page)
    short=[k for k in gates if k!='R215']
    for n in ORDER:
        for arm in ROBUST_LABELS:
            x,y=result['R215',n,arm],result['R220',n,arm]
            for key in ('true_accept','false_accept','wrong_accept','OSCR','A','R','AUROC'):
                if abs(x[key]-y[key])>1.e-7:
                    raise ValueError('Inconsistent R215 / R220 readout')
        for tag in gates:
            for arm in ('route_strict','strict_dominant'):
                if changes[tag,n,arm,'raw']['fa_added']:
                    raise ValueError('An intersection introduced an acceptance')
    by_stage=[]
    which=('hold_consensus','hold_dominant','route_strict','strict_dominant')
    for n in ORDER:
        for arm in which:
            diffs=[changes[k,n,arm,'raw'] for k in short]
            net=[int(d['gain']-d['lost']) for d in diffs]
            fa=[int(d['fa_added']-d['fa_removed']) for d in diffs]
            by_stage.append([n,ROBUST_LABELS[arm],sum(x>0 for x in net),net.count(0),sum(x<0 for x in net),
                             f'{min(net):+d} 至 {max(net):+d}',f'{min(fa):+d} 至 {max(fa):+d}'])
    main=result['R220',26,'hold_dominant']
    ref=result['R220',26,'hold_consensus']
    diff=changes['R220',26,'hold_dominant','hold_consensus']
    decision=dict(accepted_gain=int(main['true_accept']-ref['true_accept']),
                  members_changed=int(diff['changed_known']+diff['changed_unknown']),
                  oscr_change=main['OSCR']-ref['OSCR'])
    decision['passed']=(decision['accepted_gain']>0 and decision['members_changed']==0 and decision['oscr_change']>=0)
    with (folder/'decision.json').open('x',encoding='utf8') as f:
        json.dump(decision,f,ensure_ascii=False,indent=2)
        f.write('\n')
    pairs=[]
    for tag in gates:
        for n in ORDER:
            for arm in which:
                d=changes[tag,n,arm,'raw']
                z=result[tag,n,arm]
                pairs.append(dict(verifier=tag,classes=n,arm=arm,gain=int(d['gain']),lost=int(d['lost']),
                    net=int(d['gain']-d['lost']),added_unknown=int(d['fa_added']),removed_unknown=int(d['fa_removed']),
                    oscr_delta=z['OSCR']-result[tag,n,'raw']['OSCR'],known=int(z['true_accept']),
                    wrong=int(z['wrong_accept']),false=int(z['false_accept'])))
    with (folder/'paired.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=pairs[0])
        w.writeheader()
        w.writerows(pairs)
    lines=['## 末轮的同名核验','',
           '每台已知设备和未知设备各有 48 条物理查询。末轮 1,248 条已知、480 条永久未知。R220 是原部署接口，R243 是本次纳入的最近发布。阈值均为 0。','',
           table(['接口','方法','已知接对','错名接收','未知误收','正确接收 %','未知拒识 %','OSCR %','原错变对','原对变错'],
             [[tag,ROBUST_LABELS[arm],*[int(z[k]) for k in ('true_accept','wrong_accept','false_accept')],
               *[f'{z[k]:.2f}' for k in ('A','R','OSCR')],int(d['gain']),int(d['lost'])]
              for tag in ('R220','R243') for arm in ('raw','orig_direct','originals','hold_consensus','hold_dominant','route_strict','strict_dominant')
              for z,d in [(result[tag,26,arm],changes[tag,26,arm,'raw'])]]),'',
           '### 在其他核验器上能否重现','',
           '各接口独立与自己的 R88 提名对照。偏高、持平、偏低按已知正确接收的净条数计算。R220 与 R215 的输出已复核一致，合并计数。','',
           table(['类数','方法','偏高','持平','偏低','已知净变化','未知误收净变化'],by_stage),'',
           '### 新批次到达前后','',
           '前拒后认指上一期仍在库外且被拒、本期获准登记后被正确接收。本表使用最后一次新增十台设备，永久未知始终为同一批 480 条。','',
           table(['接口','方法','前拒后认','前期被拒','新增误收','纠回误收','上期接对','仍然接对'],
                 [[tag,ROBUST_LABELS[arm],*[int(trace[tag,26,arm][k]) for k in
                    ('registered_correct','previously_rejected','new_false','fixed_false','previous','retained')]]
                  for tag in ('R220','R243') for arm in ('raw','hold_consensus','hold_dominant','route_strict')]),'',
           '[各期配对结果](paired.csv) · [成员与名称变化](results/changes.csv) · [各组](results/roles.csv) · [日期和场景](results/slices.csv) · [历史变化](results/trace.csv)']
    return '\n'.join(lines)


def build(folder):
    root=folder/'results'
    status=json.loads((root/'verdict.json').read_text(encoding='utf8'))
    extended=status['policies']==44
    newest=extended or status['policies']==36
    gates=(*VERIFIERS,*[f'R{i}' for i in range(215,225)]) if extended else VERIFIERS
    anchors=dict(ANCHORS)
    later=newest or status['policies']==25
    labels=dict(LABELS,**NEW) if later else LABELS
    controls=['raw','guarded','background','bg_direct']
    if later:
        controls.extend(['prefix_evidence','pe_direct','spectral_domain'])
    if newest:
        labels.update(ROSTER)
        controls.extend(['originals','orig_direct','route_selective','route_strict','route_agreement',
                         'roster_prefix','roster_raw_direct'])
    if extended:
        labels.update(latest_agreement='R117 同名，分歧用 R107',latest_selective='R117 分歧时加验 R88',
                      latest_strict='R117 始终加验 R88',hold_consensus='保留 R88，双名通过用 R116 共识',
                      hold_latest='保留 R88，双名通过用 R117 共识',hold_paired='保留 R88，双名通过用 R117 双路',
                      hold_direct='保留 R88，双名通过用 R117 直通',hold_selective='保留 R116 选择加验，复核 R117 共识')
        controls.extend(['latest_agreement','latest_selective','latest_strict','hold_consensus'])
        anchors.update({"hold_consensus":"raw","hold_latest":"raw","hold_paired":"raw","hold_direct":"raw","hold_selective":"route_selective"})
    live=status['policies']==7
    if live:
        gates=(('R220','R243') if 'R243' in {r['verifier'] for r in read(root/'summary.csv')}
               else ('R182','R220'))
        controls=['raw','orig_direct','originals','route_agreement','route_strict','route_selective']
        labels={k:{**LABELS,**NEW,**ROSTER}[k] for k in controls}
        labels['hold_consensus']='保留 R88，双名通过用 R116 共识'
        anchors={'hold_consensus':'raw'}
    robust=status['policies']==16
    if robust:
        gates=(*VERIFIERS,*[f'R{i}' for i in range(215,244) if i not in (228,230,237)])
        labels=ROBUST_LABELS
        controls=['raw','orig_direct','originals','route_agreement','route_strict','hold_consensus','hold_dominant']
        anchors={k:'raw' for k in labels if k.startswith('hold_')}
    if status['status']!='SCORED' or status['rows']!=len(labels)*4*len(gates) or status['queries']!=1728:
        raise ValueError('Incomplete replay')
    data={k:read(root/(k+'.csv')) for k in ('summary','changes','trace','roles')}
    def index(key,*fields):
        rows=data[key]
        values={tuple(r[k] for k in ('verifier','classes','arm')+fields):r for r in rows}
        if len(values)!=len(rows):
            raise ValueError('Repeated row')
        return values
    result=index('summary')
    changes=index('changes','control')
    trace=index('trace')
    for tag in gates:
        for n in ORDER:
            for key in labels:
                m=result[tag,n,key]
                if m['known']!=48*n or m['unknown']!=48*(36-n):
                    raise ValueError('Wrong record groups')
                if abs(m['A']-100*m['true_accept']/m['known'])>1.e-7 or abs(m['R']-100*(1-m['false_accept']/m['unknown']))>1.e-7:
                    raise ValueError('Wrong fractions')
                rows=[r for r in data['roles'] if (r['verifier'],r['classes'],r['arm'])==(tag,n,key)]
                if sum(r['count'] for r in rows)!=1728 or sum(r['accepted_correct'] for r in rows)!=m['true_accept']:
                    raise ValueError('Missing group')
                for control in controls:
                    d=changes[tag,n,key,control]
                    ref=result[tag,n,control]
                    if m['true_accept']-ref['true_accept']!=d['gain']-d['lost'] or m['false_accept']-ref['false_accept']!=d['fa_added']-d['fa_removed']:
                        raise ValueError('Unpaired difference')
                if key in anchors:
                    d=changes[tag,n,key,anchors[key]]
                    if d['changed_known'] or d['changed_unknown'] or m['AUROC']!=result[tag,n,anchors[key]]['AUROC']:
                        raise ValueError('Roster membership changed')
                if key.startswith('choose_') or key=='route_held':
                    d=changes[tag,n,key,'guarded']
                    if d['changed_known'] or d['changed_unknown'] or m['AUROC']!=result[tag,n,'guarded']['AUROC']:
                        raise ValueError('Changed member policy')
                if n>6 and trace[tag,n,key]['permanent']!=480:
                    raise ValueError('Fixed unknown set changed')
    html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    packed=json.dumps(dict(labels=labels,controls=controls,gates=gates,**data),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    def table(headers,rows):
        return '\n'.join('| '+' | '.join(str(v) for v in r)+' |' for r in
                           [headers,['---']+['---:']*(len(headers)-1),*rows])
    if robust:
        return robust_report(folder,html.replace('__DATA__',packed),table,result,gates,changes,trace)
    if live:
        return live_report(folder,html.replace('__DATA__',packed),table,result,gates,labels,changes)
    with (folder/'comparison.html').open('x',encoding='utf8') as f:
        f.write(html.replace('SCALR R111','SCALR R122' if extended else 'SCALR R119' if newest else 'SCALR R116' if later else 'SCALR R111').replace('__DATA__',packed))
    parts=['## 四套验证器的配对结果','',
           '每期使用同一批物理包，每个身份 48 条。末轮已知 1,248 条，永久未知 480 条。表中正确接收和错名只统计已知。A 为被正确识别且接收的已知比例，R 为未知被拒比例。各验证器均使用自己的 PAGR 主列与原有零门限。','',
           table(['验证器','26 类提名与验证','已知接对','已知错名接收','误收未知','A（%）','R（%）','AUROC（%）','OSCR（%）','A@10（%）'],
                 [[tag,labels[k],*[int(r[f]) for f in ('true_accept','wrong_accept','false_accept')],
                   *[f'{r[f]:.2f}' for f in ('A','R','AUROC','OSCR','A_at10')]] for tag in gates
                  for k in (('raw','prefix_evidence','orig_direct','originals','route_selective','roster_selective',
                              'route_strict','roster_strict','roster_agreement','roster_raw','roster_raw_direct',
                              'roster_raw_paired') if newest else ('raw','guarded','background','sd_direct','spectral_domain','pe_direct','prefix_evidence',
                             'route_agreement','route_selective','route_strict','route_held') if later else
                            ('raw','guard_direct','guarded','bg_direct','background','raw_guarded','choose_either'))
                  for r in [result[tag,26,k]]]),'',
           'A@10 是沿分数曲线读取未知误收不超过 10% 时的最高已知正确接收率，只用于分析。各轮样本和各验证器高度相关，不将它们作为独立重复试验。','',
           *(['### 保持接收不变的身份复核','',
              '各策略与自己沿用的成员判定逐条配对。纠正、误伤只计已知，换名也含未知误收。下表各行都要求接收集合和 AUROC 保持。','',
              table(['验证器','26 类方案','接收依据','换名','已知纠正','已知误伤','净增','成员变化'],
                    [[tag,labels[k],labels[base],*[int(d[f]) for f in ('renames','gain','lost')],
                      int(d['gain']-d['lost']),int(d['changed_known']+d['changed_unknown'])]
                     for tag in gates for k,base in ANCHORS.items() for d in [changes[tag,26,k,base]]]),'',
              table(['验证器','在册数','选择加验接对','复核后接对','净增','未知误收'],
                    [[tag,n,int(a['true_accept']),int(b['true_accept']),int(b['true_accept']-a['true_accept']),
                      int(b['false_accept'])] for tag in gates for n in ORDER
                     for a,b in [(result[tag,n,'route_selective'],result[tag,n,'roster_selective'])]]),''] if newest else []),
           *(['### 分歧时加验 R88 相对于原提名的变化','',
              '只有两份 R114 提名不同，才用 R107 提名并额外核验原始 R88 名称。统计 R88 对照到此项的逐记录变化。未知误收总数持平时，也可能有部分新误收和部分原误收被纠回。','',
              table(['验证器','在册数','新增接对','损失接对','净变化','新增误收','纠回误收','误收净变化'],
                    [[tag,n,int(d['gain']),int(d['lost']),int(d['gain']-d['lost']),int(d['fa_added']),
                      int(d['fa_removed']),int(d['fa_added']-d['fa_removed'])] for tag in gates for n in ORDER
                     for d in [changes[tag,n,'route_selective','raw']]]),''] if later else []),
           '### 固定 R107 接收集合的换名','',
           ('R114 两路同名且该名称的核验分数更高时，在 R107 接收集合内换名。' if later else '校准证据至少一路同意且新名称的核验分数严格更高时换名。')+'下面统计两种方法共同接收的包，净增只计已知由错误变正确减去由正确变错误。其他换名包括两次都错的已知记录和未知误收后的身份变化。','',
           table(['验证器','在册数','换名数','已知纠正','已知误伤','净增','成员判断变化'],
                 [[tag,n,*[int(d[f]) for f in ('renames','gain','lost')],int(d['gain']-d['lost']),
                   int(d['changed_known']+d['changed_unknown'])] for tag in gates for n in ORDER
                  for d in [changes[tag,n,'route_held' if later else 'choose_either','guarded']]]),'',
           '### 末批注册与永久未知','',
           '本批注册 10 个身份，共 480 条。前拒后认是这些记录在 16 类时被拒、在 26 类时被正确识别且接收的条数。永久未知始终为另外 480 条。','',
           table(['验证器','方法','本批此前被拒','前拒后认','新误收永久未知','纠回永久未知','上期接对','保持接对'],
                 [[tag,labels[k],*[int(r[f]) for f in ('previously_rejected','registered_correct','new_false','fixed_false','previous','retained')]]
                  for tag in gates for k in (('raw','route_selective','roster_selective','route_strict',
                                                           'roster_strict','roster_raw') if newest else
                                                          ('raw','guarded','prefix_evidence','route_agreement',
                                                          'route_selective','route_strict') if later else
                                                          ('raw','guarded','background','raw_guarded'))
                  for r in [trace[tag,26,k]]]),'',
           f'[全部 {len(result)} 行](results/summary.csv) · [逐包配对计数](results/changes.csv) · [旧类与新类](results/roles.csv) · [相邻注册](results/trace.csv) · [日期和场景](results/slices.csv) · [评分状态](results/verdict.json)']
    if extended:
        parts=['## 固定接收规则的跨版本联测','',
               '每身份 48 条，末轮 1,248 条已知、480 条永久未知。A 为已知正确接收率，R 为未知拒识率。R220 属于 R215 的另一实现。所有行共享同一接收机、同一批观测。各版本独立核验，未混合分数。','',
               table(['核验器','R88 接对','双名通过后接对','纠正','误伤','净增','未知误收','成员改变','OSCR %','ΔOSCR'],
                  [[t,int(a['true_accept']),int(b['true_accept']),int(d['gain']),int(d['lost']),
                    int(d['gain']-d['lost']),int(b['false_accept']),int(d['changed_known']+d['changed_unknown']),
                    f"{b['OSCR']:.2f}",f"{b['OSCR']-a['OSCR']:+.2f}"] for t in gates
                   for a,b,d in [(result[t,26,'raw'],result[t,26,'hold_consensus'],changes[t,26,'hold_consensus','raw'])]]),'',
               '### 不同交接的末轮取舍','',
               '每格为已知接对数 / 未知误收数。R116 使用 R114 双路与直通一致时的首选，分歧时采用 R107。选择加验只在有分歧时附加 R88 核验。严格加验要求每条都通过两名核验。保留 R88 接收时，只在两个名称都通过时换名。','',
               table(['核验器','R88','R117 直通','R117 双路','R116 选择','R116 严格','R117 选择','R117 严格','保留 R88 换名'],
                   [[t,*[f"{int(v['true_accept'])} / {int(v['false_accept'])}" for k in
                        ('raw','orig_direct','originals','route_selective','route_strict','latest_selective',
                         'latest_strict','hold_consensus') for v in [result[t,26,k]]]] for t in gates]),'',
               '### 保留 R88 接收的四期变化','',
               '记录每个阶段相对原提名净多接对的条数。接收集合保持，未知误收不变。末批前拒后认指 16 类时被拒、在 26 类时正确接收的本批记录。','',
               table(['核验器','6 类','11 类','16 类','26 类','前拒后认原数','前拒后认现数'],
                  [[t,*[int(result[t,n,'hold_consensus']['true_accept']-result[t,n,'raw']['true_accept'])
                         for n in ORDER],*[int(trace[t,26,k]['registered_correct']) for k in ('raw','hold_consensus')]]
                   for t in gates]),'',
               '条件换名在每个门限重新计算。OSCR 遍历原始成员分与两个核验分的较小值，同分事件同时生效。门限为 0 的接对、错认、拒绝和逐包配对计数单独核算。','',parts[-1]]
    return '\n'.join(parts)


if __name__=='__main__':
    print(build(Path(sys.argv[1])))
