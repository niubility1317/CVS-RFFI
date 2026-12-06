
from csv import DictWriter
import json
from pathlib import Path

root = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

spec = read(root/'registration-spec.json')
run = spec['run_id']
report = Path('project:/automation_reports/CV-SincNet') / run
done = read(root/'score/complete.json')
if (done['status'], done['run_id'], done['truth_last']) != ('ANALYZED', run, True):
    raise ValueError('Both independent scores for the registered run are required')

scenes = dict(clean='Clean', practical_high='高强度', practical_mid='中强度',
              practical_low_suburban='低郊区', practical_high_urban='高城区',
              practical_mid_urban='中城区', practical_low_urban='低城区', six_scene='六景等权均值')
modes = ('direct', 'dura', 'real_gain', 'candidate')
headlines = ('six_scene', 'practical_low_urban', 'clean')
risk = {'lora': (('n210_3', 'practical_low_urban'), ('pluto_2', 'six_scene'), ('rtl_4', 'practical_mid_urban'),
                 ('rtl_4', 'clean'), ('n210_2', 'practical_low_urban')),
        'wisig': (('14-7', 'six_scene'), ('14-7', 'practical_low_urban'), ('14-7', 'practical_low_suburban'),
                  ('14-7', 'clean'), ('7-7', 'six_scene'))}
overall, paired, groups = [], [], []
summary, details, highlighted, risks, worst, costs, sensitivity, checks = [], [], [], [], [], [], [], []
for ds, name, count, strong, matched_dura, batch in (
        ('lora', 'LoRa', 30000, 'real_gain', 'LoRa R69 适配', 4),
        ('wisig', 'WiSig', 168000, 'dura', 'DURA v1.0', 24)):
    labels = dict(direct='直通', dura=matched_dura, real_gain='实增益', candidate='正式候选')
    score = read(root/f'score/{ds}/scores.json')
    fit = read(root/f'readback/{ds}/fit.json')
    frozen = read(root/f'readback/{ds}/predictions-frozen.json')
    timing = read(root/f'readback/{ds}/source-b1.json')
    if (score['n_physical'], score['truth_last'], fit['steps'], fit['run_id'], frozen['source_run'],
            frozen['count']) != (count, True, 4800, run, run, count):
        raise ValueError('Formal counts, fit identity or scoring boundary differs')
    checks.append(f"{name}{'三项整体数值达线' if score['all_three_numeric_checks_pass'] else '至少一项低于强对照'}")
    details.extend((f'### {name}（{count:,} 个物理包）', '',
                    f'| 场景 | 直通 | {matched_dura} | 实增益 | 正式候选 |',
                    '| --- | ---: | ---: | ---: | ---: |'))
    for scene, display in scenes.items():
        values = {mode: 100 * (item['six_accuracy'] if scene == 'six_scene' else item['accuracy'][scene])
                  for mode, item in score['readouts'].items()}
        details.append(f'| {display} | ' + ' | '.join(f'{values[mode]:.4f}%' for mode in modes) + ' |')
        for mode in modes:
            overall.append(dict(dataset=name, scene=scene, mode=mode, packets=count, accuracy_pct=values[mode]))
        if scene in headlines:
            ref = max(('dura', 'real_gain'), key=values.__getitem__)
            summary.append(f"| {name} | {display} | {values['candidate']:.4f}% | {labels[ref]} {values[ref]:.4f}% | {values['candidate']-values[ref]:+.4f} |")
            cell = score['paired'][ref][scene]
            low, high = cell['ci95_difference_pp']
            highlighted.append(f"| {name} | {display} | {labels[ref]} | {cell['repaired']:,}／{cell['harmed']:,}／{cell['net']:+,} | [{low:+.4f}, {high:+.4f}] |")
    details.append('')
    for ref, view in score['paired'].items():
        for scene, row in view.items():
            low, high = row['ci95_difference_pp']
            paired.append(dict(dataset=name, control=ref, scene=scene, packets=count, repaired=row['repaired'],
                               harmed=row['harmed'], net=row['net'], diff_pp=row['difference_pp'],
                               ci95_low=low, ci95_high=high))
    for field, members in score['groups'].items():
        rows = []
        for group, member in members.items():
            n = member['n']
            for ref, view in member['candidate_vs'].items():
                for scene, diff in view.items():
                    denom = n * (6 if scene == 'six_scene' else 1)
                    correct = [member['modes'][mode]['six_correct'] if scene == 'six_scene'
                               else member['modes'][mode]['counts'][scene] for mode in ('candidate', ref)]
                    row = dict(dataset=name, grouping=field, group=group, packets=n, control=ref, scene=scene,
                               candidate_accuracy_pct=100*correct[0]/denom, control_accuracy_pct=100*correct[1]/denom,
                               repaired=diff['repaired'], harmed=diff['harmed'], net=diff['net'], diff_pp=100*diff['net']/denom)
                    rows.append(row)
        groups.extend(rows)
        worst_row = min((r for r in rows if r['control'] == strong), key=lambda r: r['diff_pp'])
        field_name = dict(receiver='接收机', transmitter='发射机', label='发射机索引', day='日期')[field]
        worst.append(f"- {name} 最低{field_name}差值为 {worst_row['group']} 的{scenes[worst_row['scene']]}，"
                     f"相对{labels[strong]} {worst_row['diff_pp']:+.4f} 个百分点，{worst_row['packets']:,} 包。")
        if field == 'receiver':
            for key in risk[ds]:
                row = next(r for r in rows if r['control'] == strong and (r['group'], r['scene']) == key)
                risks.append(f"| {name} | {row['group']} | {scenes[row['scene']]} | {labels[strong]} | "
                             f"{row['candidate_accuracy_pct']:.4f}%／{row['control_accuracy_pct']:.4f}% | "
                             f"{row['repaired']}／{row['harmed']} | {row['diff_pp']:+.4f} |")
    probe = score['development_panels_excluded']
    changes = '／'.join(f"{probe['paired'][strong][v]['difference_pp']:+.4f}" for v in headlines)
    sensitivity.append(f"- {name} 排除提名面板 {probe['count']:,} 包，余 {probe['n_physical']:,} 包。"
                       f"六景、低城区、Clean 相对{labels[strong]}依次为 {changes} 个百分点。")
    peak = fit['peak_cuda_allocated_bytes']/2**30
    prediction_peak = max(part['peak_cuda_bytes'] for part in frozen['shards'])/2**30
    batches = '／'.join(str(part['batch']) for part in frozen['shards'])
    costs.append(f"| {name} | {fit['parameters']:,}／{fit['trainable_parameters']:,} | "
                 f"{fit['training_rows']:,}／{fit['source_holdout_rows']:,}／{batch} | "
                 f"{fit['fit_pair_cache_seconds']:.1f}／{fit['train_seconds']:.1f} | {peak:.2f}／{prediction_peak:.2f} | "
                 f"{timing['median_ms']:.2f}／{timing['p95_ms']:.2f} | {batches} |")
for suffix, values in (('overall', overall), ('paired', paired), ('groups', groups)):
    write_csv(report/f'{suffix}.csv', values)
base_text = [
    '# 逐包作用能量归一化版 4,800 步新种子正式复验', '',
    '两侧均完成训练、全量七景和独立真值评分。' + '，'.join(checks) + '。接收机和发射机的变化见下表与完整分组。',
    '', '| 数据集 | 指标 | 正式候选 | 较高匹配对照 | 差值（百分点） |',
    '| --- | --- | ---: | ---: | ---: |', *summary,
    '', '## 全量七景', '', *details,
    '## 同包变化和历史风险接收机', '',
    '按接收机分层重采样物理包 2,000 次。同包六景在重采样中共同移动，六景改对与改错按包次计。',
    '', '| 数据集 | 指标 | 对照 | 改对／改错／净变化 | 95% 区间（百分点） |',
    '| --- | --- | --- | ---: | ---: |', *highlighted,
    '', '| 数据集 | 接收机 | 场景 | 对照 | 准确率候选／对照 | 改对／改错 | 差值（百分点） |',
    '| --- | --- | --- | --- | ---: | ---: | ---: |', *risks, '', *worst,
    '', 'LoRa 采集归档无逐包日期字段。WiSig 分组包括接收机、发射机索引和日期。',
    '', '## 训练和成本', '',
    '两侧使用同一双阶段恢复类和逐包作用功率归一化求解。各自从零输出的新时域先验和正实谱增益头训练，保留原合法 R02、R07、对应强分支及四项源保护缓冲区。LoRa 为原生 8,192 点复数 IQ，WiSig 为原生 2×256 点 I/Q。前端强分支分别为原生实增益和完整合法 R17。',
    '',
    '使用两条源 U 模拟受扰观测和同包 Clean。监督为 W24 E104 或 Tri-SIG-TIME SSL F0 默认头的 Clean 软分布，并加入相位对齐的配对误差、原强分支退化惩罚、困难视图排序与 Clean 保持。AdamW 学习率为 0.00065，固定末步 4,800。硬伪标签、源 U 真 TX、V 训练及目标训练访问均为零。',
    '', '| 数据集 | 总参数／训练参数 | 源训练／保留物理包／批量 | 缓存／训练（秒） | 训练／预测峰值（GiB） | B1 中位／P95（ms） | 测试分片批量 |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |', *costs,
    '', 'B1 是合法源 IQ 经恢复及冻结默认头判决实测，8 次预热和 20 次同步计时。',
    '', '本轮重训两侧融合模块，LoRa 种子为 2026120371，WiSig 为 2026120379。两侧使用原已授权源包库，新的种子同时改变初始化、库内训练与诊断留出分配以及批次顺序。正式物理样本、实际信道观测、预算和对照沿用登记。',
    '', '## 数据曝光', '',
    '本轮依据既有正式成绩固定复验对象。LoRa Full 与 WiSig Main 均已有历史结果曝光。剔除早期提名面板仅作敏感性分析，结论限定于已曝光基准的独立重训复验。',
    '', *sensitivity, '',
    ' · '.join(f'[{label}]({path.as_posix()})' for label, path in (
        ('实验登记', report/'experiment.json'), ('七景准确率', report/'overall.csv'),
        ('同包明细和区间', report/'paired.csv'), ('RX／TX／日期分组', report/'groups.csv'),
        ('LoRa 独立评分', root/'score/lora/scores.json'), ('WiSig 独立评分', root/'score/wisig/scores.json'),
        ('LoRa 权重', root/'readback/lora/priors.pt'), ('WiSig 权重', root/'readback/wisig/priors.pt')))]
temp = report/'report.tmp.md'
temp.write_text('\n'.join(base_text)+'\n', encoding='utf-8')
temp.replace(report/'report.md')
print('\n'.join(summary))
