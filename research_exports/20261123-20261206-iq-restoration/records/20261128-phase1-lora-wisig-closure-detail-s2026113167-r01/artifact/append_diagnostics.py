import json
from pathlib import Path

import numpy as np

local = Path(__file__).resolve().parent
root = local/'readback'
prior = local.parent/'20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01'/'readback'
report = Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-closure-detail-s2026113167-r01/report.md')
screens = {'clean':'Clean','practical_low_urban':'低城区'}
names = {'phase_closure_detail':'闭合相位保真','standard_detail':'原配对谱损失'}
score = json.loads((root/'scores.json').read_text(encoding='utf-8'))
lines = [
    '## 局部复相位保真与共同错包',
    '',
    '所有统计均在两套预测冻结并独立评分后计算。合法源域的同包 Clean IQ 只用于波形诊断，'
    '按包计算闭合相位误差，并对输出和参考做独立 RMS 归一化与包级相位对齐后计算 NMSE。'
    '表中报告 160 个包间中位数。改动 RMS 以各接收包的 RMS 为分母。',
    '',
    '| 数据集 | 场景 | 路径 | 触发／满额 | 接收／输出闭合误差 | 输出对齐 NMSE | 改动 RMS |',
    '|---|---|---|---:|---:|---:|---:|',
]
counts = []
for dataset, label in [('lora','LoRa'),('wisig','WiSig')]:
    data = json.loads((root/f'{dataset}-diagnose_closure.json').read_text(encoding='utf-8'))
    assert data['n']==160 and data['F_reads']==data['TX_reads']==data['targets']==0
    before = prior/dataset/'predictions.npz'
    after = root/dataset/'predictions.npz'
    with np.load(before,allow_pickle=False) as prev, np.load(after,allow_pickle=False) as cur:
        assert np.array_equal(prev['ids'],cur['ids'])
        assert all(np.array_equal(prev[v][:3],cur[v][:3]) for v in screens)
    rows = data['closure_diagnostics']
    for view, scene in screens.items():
        for key, name in names.items():
            results = rows[view][key]
            base = rows[view]['raw_closure']['median']
            measures = [results[x]['median'] for x in ('closure','aligned_nmse','edit_rms')]
            lines.append(f"| {label} | {scene} | {name} | {results['activated']}／{results['fully_activated']} | "
                         f"{base:.5f}／{measures[0]:.5f} | {measures[1]:.4f} | {measures[2]:.4f} |")
    results = score['results'][dataset]
    view = 'practical_low_urban'
    total = results['all_controls_wrong'][view]
    gains = results['corrected_when_all_controls_wrong']
    counts.append(f"- {label} 低城区三条原对照（直通、旧 DURA、旧实增益）共同错 {total}/160 包。"
                  f"闭合保真版纠正 {gains['phase_closure_detail'][view]} 包，原配对谱损失版纠正 {gains['standard_detail'][view]} 包。")
lines.extend(['',*counts,'',
              'LoRa 低城区闭合误差中位数从匹配控制的 0.01938 降至候选的 0.01303，'
              '两者识别同为 49/160。WiSig 对应误差为 0.18817 与 0.18789，'
              '识别由 83/160 增至 85/160，配对区间跨零。'
              '候选对 LoRa 的 48 个共同错包多纠正 2 包，整行的同包净变化仍为 0。'
              '这轮识别结果表明，局部闭合相位误差降低不足以保证原识别器从恢复中净获益。'
              '两套数据均未晋级，未访问 Full 目标。',
              '',
              '同域的两条候选都共享原生前导加权 DURA 并从零训练。'
              '波形和特征误差只作机制诊断，晋级以同包识别净收益、区间和 Clean 保持为准。',
              '',
              'N607 通过独立 P0/P1、单次归档校验、远端编译和运行核验。'
              'dispatcher PID 4024142，LoRa GPU3 / PID 4024224，WiSig GPU0 / PID 4024288。'
              '真实源梯度和冻结 checkpoint 无 query 烟测均通过。'])
text = report.read_text(encoding='utf-8')
if '## 局部复相位保真与共同错包' in text:
    raise ValueError('Result section already present')
report.write_text(text.rstrip()+'\n\n'+'\n'.join(lines)+'\n',encoding='utf-8')
