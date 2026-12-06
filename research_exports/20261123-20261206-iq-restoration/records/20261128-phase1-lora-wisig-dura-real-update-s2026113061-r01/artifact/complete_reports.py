import json
from pathlib import Path


reference = Path('project:/local_artifacts/20261128-phase1-lora-dura-stage2-reference-s2026113057-r02')
fusion = Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-real-update-s2026113061-r02')
scene_names = {'clean': 'Clean', 'practical_low_urban': '低城区'}
controls = {'direct':'直通', 'dura':'DURA', 'real_gain':'实增益', 'dura_stage2':'双阶段 DURA',
            'frequency_real':'统一实增益更新', 'data_only':'未约束的观测更新'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(results, methods, count):
    rows = [
        '| 数据集与场景 | '+ ' | '.join(controls[m] for m in methods) + ' |',
        '|---|' + '---:|'*len(methods),
    ]
    for dataset, data in results.items():
        for view, values in data['correct'].items():
            counts = [values[m] for m in methods]
            assert all(0 <= c <= count for c in counts)
            rows.append(f'| {dataset} {scene_names[view]} | ' + ' | '.join(
                f'{c}/{count}（{100*c/count:.2f}%）' for c in counts) + ' |')
    return '\n'.join(rows)


def paired_table(results, candidate):
    rows = ['| 数据集 | 场景 | 对照 | 改对 | 改错 | 净变化 | 95% 配对区间 |',
            '|---|---|---|---:|---:|---:|---:|']
    for dataset, data in results.items():
        for mode, values in data['paired'].items():
            for view, v in values.items():
                net = data['correct'][view][candidate] - data['correct'][view][mode]
                assert net == v['net'] == v['repairs']-v['harms']
                lo, hi = v['ci95']
                rows.append(f"| {dataset} | {scene_names[view]} | {controls[mode]} | {v['repairs']} | {v['harms']} | "
                            f"{net:+d} | {lo:+.2f} 至 {hi:+.2f} |")
    return '\n'.join(rows)


def result_ref(root):
    return f'[独立评分与冻结证据](project:/local_artifacts/{root.name}/readback)'


def prereg(root):
    return Path(f'project:/automation_reports/CV-SincNet/{root.name}/report.md')


def record(root, output):
    path = prereg(root)
    text = path.read_text(encoding='utf-8')
    if '## 独立评分结果' in text:
        raise ValueError('Result report already present')
    text = text.replace('当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）',
                        '当前登记状态：ANALYZED（源域屏查完成）')
    separator = '## 结果与覆盖'
    path.write_text(text.split(separator)[0].rstrip()+output, encoding='utf-8')


def report_reference():
    readback = reference/'readback'
    metrics = read(readback/'scores.json')
    ancestor = reference.with_name(reference.name.removesuffix('r02')+'r01')
    fit = read(ancestor/'readback'/'fit.json')
    duration = read(readback/'timing.json')
    assert read(readback/'state.json')['status'] == 'ANALYZED'
    assert metrics['truth_last'] and metrics['target_reads'] == 0 and metrics['count'] == 160
    assert sum(p[1] for p in fit['phases']) == 18000 and fit['parameters'] == 266951
    assert read(readback/'smoke.json')['status'] == 'PASS'
    methods = ['direct','dura','real_gain','dura_stage2']
    result = {'LoRa': metrics}
    loss = '最终阶段损失为末阶段 IQ NMSE 与对数功率谱误差，加 0.15 倍前一阶段 IQ NMSE。'
    summary = (
        '\n\n## 独立评分结果\n\n'
        'LoRa 双阶段结构对照在 b200_1 的预登记 160 个源 V 包评分完成。表中 DURA 是历史三阶段 LoRa 原生 R17。'
        '新对照用 LoRa U_s 原生 IQ 与同包通用模拟配对，从零训练两阶段 R69 结构。训练未读取 W24、TX 真值、V 或目标数据。'
        f'冻结选择固定在第 18,000 步。{loss}\n\n'
        + table(result, methods, 160) + '\n\n'
        + paired_table(result, 'dura_stage2') + '\n\n'
        + f"新增模型 {fit['parameters']:,} 个参数，共耗时 {fit['seconds']/60:.2f} 分钟，"
          f"峰值 CUDA 分配 {fit['peak_cuda_bytes']/2**30:.2f} GiB。RTX 3090、FP32、B1 原生完整 8192 点"
          f"恢复中位时延 {duration['G']['median_ms']:.2f} ms，恢复接 E104 中位时延 {duration['GF']['median_ms']:.2f} ms。"
          '这是原生 eager 路径在源包上的观测，包含 W24 主机端预处理的恢复加识别时延单列。'
          '训练完成后严格载入冻结模型接同一 E104，用两个 U_s 包完成无 query 冒烟。'
          '本任务只补齐源域匹配对照。正式六景、样本日期分组和完整接收机比较待对应正式矩阵。\n\n'
        + result_ref(reference)
        + f' · [原 r01 冻结权重](project:/local_artifacts/{ancestor.name}/readback/dura_stage2.pt)\n'
    )
    record(reference, summary)


def report_fusion():
    readback = fusion/'readback'
    metrics = read(readback/'scores.json')
    assert read(readback/'state.json')['status'] == 'ANALYZED'
    assert metrics['truth_last'] and metrics['target_reads'] == 0 and metrics['n_per_view'] == 160
    result = {name: metrics['results'][key] for name, key in (('LoRa','lora'),('WiSig','wisig'))}
    methods = ['direct','dura','real_gain','frequency_real','data_only']
    notes = []
    for name, value in result.items():
        assert sum(row['n'] for row in value['per_tx'].values()) == 160
        low = value['correct']['practical_low_urban']
        assert all(sum(row['correct']['practical_low_urban'][method] for row in value['per_tx'].values()) == low[method]
                   for method in methods)
        folder = readback/name.lower()
        proof = read(folder/'complete.json')
        assert proof['status'] == 'PREDICTIONS_FROZEN' and proof['source_truth_reads'] == 0
        if name == 'WiSig':
            ancestor = fusion.with_name(fusion.name.removesuffix('r02')+'r01')
            old = ancestor/'readback'/'wisig'/'predictions.npz'
            assert (folder/'predictions.npz').read_bytes() == old.read_bytes()
        t = read(folder/'timing.json')['timings']
        eligibility = '通过' if value['promote'] else '未通过'
        clean = '通过' if value['clean_pass'] else '未通过'
        decision = '达到' if value['low_urban_pass'] else '未达到'
        notes.append(f"- {name} Clean 保持{clean}，低城区{decision}预登记门槛，筛查{eligibility}。"
                     f"RTX 3090 上同一估计作用量和底座条件下，统一实增益更新及未约束观测更新的 B1 中位时延分别为 "
                     f"{t['frequency_real']['median_ms']:.2f} ms 和 {t['data_only']['median_ms']:.2f} ms。"
                     '这两项只计求解。')
    matrix = table(result, methods, 160)
    pairs = paired_table(result, 'frequency_real')
    summary = (
        '\n\n## 独立评分结果\n\n'
        'LoRa 与 WiSig 使用同一顺序和核心实现。两阶段 DURA 估计观测作用与噪声方差，'
        '输出再经同一个两步投影共轭梯度求解器，施加逐频点非负实增益。'
        '对增益更新限制原 DURA 编辑复数方向及总范数，保留 DURA 输出的频谱相位。'
        'LoRa 用原生 8192 点及本域独立训练的双阶段权重，WiSig 用 256 点及固定原 R69 权重。'
        '融合读出新增可训练参数和训练步数均为零。两套分类器和历史单独实增益对照冻结。\n\n'
        'LoRa b200_1 与 WiSig 物理 RX3 各 160 个源验证包，与前两轮物理包逐个排除。'
        'WiSig 仍来自历史曾暴露的 1,800 包源域面板。'
        '两个接收机的两景预测全部冻结后才接入源 V TX 真值。目标读取为零。\n\n'
        + matrix + '\n\n' + pairs + '\n\n' + '\n'.join(notes) + '\n\n'
        '逐 TX 正确数和各组样本数见独立评分 JSON。单接收机结果和置信区间只适用于本次源域筛查。'
        '推理成本为本次实测求解段，加恢复与读头的统一全链路时延待完整验证。'
        '完整七景、全接收机、日期分组和 WiSig 实增益 Full 参考待正式测试。\n\n'
        + result_ref(fusion) + '\n'
    )
    record(fusion, summary)


if __name__ == '__main__':
    import sys
    {'reference':report_reference, 'fusion':report_fusion}[sys.argv[1]]()
