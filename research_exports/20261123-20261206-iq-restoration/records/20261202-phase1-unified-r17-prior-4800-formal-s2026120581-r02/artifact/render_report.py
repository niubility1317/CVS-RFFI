from csv import DictWriter
import json
from pathlib import Path

root = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write_csv(path, data):
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        rows = DictWriter(out, fieldnames=list(data[0]))
        rows.writeheader()
        rows.writerows(data)

spec = read(root / 'registration-spec.json')
report = Path('project:/automation_reports/CV-SincNet') / spec['run_id']
completion = read(root/'score/complete.json')
if (completion['status'], completion['run_id'], completion['truth_last']) != ('ANALYZED', spec['run_id'], True):
    raise ValueError('The exact two independent formal scores are required')

scenes = dict(clean='Clean', practical_high='高强度', practical_mid='中强度', practical_low_suburban='低郊区',
              practical_high_urban='高城区', practical_mid_urban='中城区', practical_low_urban='低城区', six_scene='六景等权均值')
methods = dict(direct='直通', dura='DURA／LoRa R69', real_gain='实增益', previous_1200='原 1,200 步', candidate='本轮 4,800 步')
highlights = ('six_scene','practical_low_urban','clean')
overall, paired, groups = [], [], []
summary, details, thresholds, costs, decrements, sensitivity, key_pairs = [], [], [], [], [], [], []

def control_name(dataset, name):
    if name == 'dura':
        return 'LoRa R69' if dataset == 'lora' else 'DURA v1.0'
    return methods[name]

def rate(correct, n, scene):
    return 100 * correct / (n * (6 if scene == 'six_scene' else 1))

for ds, name, strong, batch in (('lora','LoRa','real_gain',4),('wisig','WiSig','dura',15)):
    scores = read(root/f'score/{ds}/scores.json')
    count, matrix = scores['n_physical'], scores['readouts']
    fit = read(root/f'readback/{ds}/fit.json')
    frozen = read(root/f'readback/{ds}/predictions-frozen.json')
    b1 = read(root/f'readback/{ds}/source-b1.json')
    if (fit['run_id'], fit['steps'], frozen['count'], scores['truth_last']) != (spec['run_id'],4800,count,True):
        raise ValueError('Fit or physical coverage differs from the registered run')
    thresholds.append(f"{name} {'三项数值均达线' if scores['all_three_numeric_checks_pass'] else '至少一项低于强对照'}")
    details += [f'### {name}（{count:,} 个物理包）','',
                f"| 场景 | 直通 | {control_name(ds,'dura')} | 实增益 | 1,200 步 | 4,800 步 |",
                '| --- | ---: | ---: | ---: | ---: | ---: |']
    for scene, label in scenes.items():
        values = {key: 100*(matrix[key]['six_accuracy'] if scene == 'six_scene' else matrix[key]['accuracy'][scene])
                  for key in methods}
        details.append(f'| {label} | ' + ' | '.join(f'{v:.4f}%' for v in values.values()) + ' |')
        for key, value in values.items():
            overall.append(dict(dataset=name, scene=scene, mode=key, packets=count, accuracy_pct=round(value, 7)))
        if scene in highlights:
            ref = max(('dura','real_gain'), key=values.__getitem__)
            new, prior = values['candidate'], values['previous_1200']
            summary.append(f"| {name} | {label} | {new:.4f}% | {prior:.4f}% | {control_name(ds,ref)} {values[ref]:.4f}% | {new-prior:+.4f} | {new-values[ref]:+.4f} |")
    details.append('')
    for key, entries in scores['paired'].items():
        for scene, row in entries.items():
            lo, hi = row['ci95_difference_pp']
            paired.append(dict(dataset=name, control=key, scene=scene, packets=count, repaired=row['repaired'],
                               harmed=row['harmed'], net=row['net'], diff_pp=row['difference_pp'], ci95_low=lo, ci95_high=hi))
            if key in (strong,'previous_1200') and scene in highlights:
                key_pairs.append(f"| {name} | {control_name(ds,key)} | {scenes[scene]} | {row['repaired']:,}／{row['harmed']:,}／{row['net']:+,} | {row['difference_pp']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    for field, members in scores['groups'].items():
        worst = None
        for label, data in members.items():
            n = data['n']
            for key, changed in data['candidate_vs'].items():
                methods_of_group = data['modes']
                for scene, row in changed.items():
                    measure = 'six_correct' if scene == 'six_scene' else 'counts'
                    correct = [methods_of_group[m][measure] for m in ('candidate',key)]
                    if measure == 'counts':
                        correct = [x[scene] for x in correct]
                    diff = rate(row['net'], n, scene)
                    if key == strong and (worst is None or diff < worst[0]):
                        worst = diff, label, scene, n
                    groups.append(dict(dataset=name, grouping=field, group=label, packets=n, control=key, scene=scene,
                                       candidate_accuracy_pct=rate(correct[0],n,scene), control_accuracy_pct=rate(correct[1],n,scene),
                                       repaired=row['repaired'], harmed=row['harmed'], net=row['net'], diff_pp=diff))
        diff, label, scene, count_group = worst
        kind = dict(receiver='接收机', transmitter='发射机', label='发射机索引', day='日期')[field]
        decrements.append(f'- {name} 相对强对照的最大{kind}下降出现在 {label} 的{scenes[scene]}，{diff:+.4f} 个百分点，{count_group:,} 个物理包。')
    series = scores['development_panels_excluded']
    changes = '／'.join(f"{series['paired'][strong][metric]['difference_pp']:+.4f}" for metric in highlights)
    sensitivity.append(f"- {name} 排除原晋级面板 {series['count']:,} 包后，余下 {series['n_physical']:,} 包的六景、低城区和 Clean 相对强对照变化为 {changes} 个百分点。")
    memory = fit['peak_cuda_bytes']/1024**3
    pred = '／'.join(str(part['batch']) for part in frozen['shards'])
    costs.append(f"| {name} | {fit['parameters']:,}／{fit['trained_parameters']:,} | {fit['source_U']:,}／{batch} | {fit['preparation_seconds']:.1f}／{fit['fit_seconds']:.1f} | {memory:.2f} | {3*4800*batch:,} | {b1['median_ms']:.2f}／{b1['p95_ms']:.2f} | {pred} |")

write_csv(report/'overall.csv', overall)
write_csv(report/'paired.csv', paired)
write_csv(report/'groups.csv', groups)
summary = ['| 数据集 | 指标 | 4,800 步 | 1,200 步 | 强对照 | 对 1,200 步差值（百分点） | 对强对照差值（百分点） |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |', *summary]
paragraphs = [
    '# R17 三段先验与分级实增益 4,800 步正式重训','',
    'LoRa 和 WiSig 均完成训练、七景预测和独立真值评分。' + '，'.join(thresholds) + '。LoRa 六景和低城区超过实增益，Clean 差 4 包。WiSig 三项均低于 DURA v1.0，双数据集目标未达成。','',
    *summary,'','## 正式逐景结果','',*details,
    'LoRa 使用 15 台测试接收机各 2,000 包，共 30,000 个原生 8,192 点物理包。WiSig Main 含 cross_rx 126,000 及 cross_both 42,000 个原生双通道 256 点物理包。两侧分别采用冻结 W24 E104 和 Tri-SIG-TIME SSL F0 的默认头。LoRa 的 DURA 为同合同 R69 适配。WiSig 为同口径 DURA v1.0 Graph/RR。','',
    '## 同包变化和分组','',
    '按接收机分层重采样物理包 2,000 次。同一物理包的六景共同重采样，六景改对、改错以场景包次计。','',
    '| 数据集 | 对照 | 指标 | 改对／改错／净变化 | 差值（百分点） | 95% 配对区间（百分点） |',
    '| --- | --- | --- | ---: | ---: | ---: |',*key_pairs,'',
    *decrements,'',
    'LoRa 采集归档没有逐包日期。WiSig 分组包括接收机、发射机索引和日期。','',
    '## 训练和实测成本','',
    '两边共用 R17 三轮物理解算、三段先验和分级正实增益头。从各自合法原父分支和新优化器开始，两个源受扰视图、同包 clean、采样种子和目标函数沿用 1,200 步版。固定末步为 4,800。两侧以各自冻结默认教师的软类别分布训练。硬伪标签为零。源 U 真 TX、源 V、目标 IQ、目标真值及统计未进入训练。','',
    '| 数据集 | 总参数／训练参数 | 源 U 包／批量 | 准备／训练（秒） | 训练 CUDA 峰值 GiB | 梯度阶段教师样本次 | B1 中位／P95（ms） | 正式分片批量 |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',*costs,'',
    'B1 在 RTX 3090 上用一条合法源 IQ，计入恢复至默认头判决，8 次预热和 20 次设备同步测量。','',
    '## 曝光范围','',
    '候选依据已曝光的正式结果提名。这是预登记的全量开发性复现。保留以下原晋级面板的排除敏感性分析。','',
    *sensitivity,'',
    ' · '.join(f'[{name}]({path.as_posix()})' for name,path in (
        ('实验登记',report/'experiment.json'),('逐景结果',report/'overall.csv'),('同包结果',report/'paired.csv'),
        ('分组结果',report/'groups.csv'),('LoRa 独立评分',root/'score/lora/scores.json'),('WiSig 独立评分',root/'score/wisig/scores.json'),
        ('LoRa 末步权重',root/'readback/lora/model.pt'),('WiSig 末步权重',root/'readback/wisig/model.pt')))]
(report/'report.md').write_text('\n'.join(paragraphs)+'\n',encoding='utf-8')
print('\n'.join(summary))
