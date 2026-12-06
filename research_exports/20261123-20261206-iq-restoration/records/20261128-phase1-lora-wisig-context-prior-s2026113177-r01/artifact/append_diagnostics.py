import json
from pathlib import Path

import numpy as np

local = Path(__file__).resolve().parent
root = local/'readback'
prior = local.parent/'20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01'/'readback'
report = Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-context-prior-s2026113177-r01/report.md')
views = {'clean':'Clean','practical_low_urban':'低城区'}
names = {'global_tf_prior':'整包时频先验','local_tf_prior':'局部时频先验'}
evidence = json.loads((root/'scores.json').read_text(encoding='utf-8'))
lines = [
    '## 整包上下文作用与共同错包',
    '',
    '预测冻结并独立评分后，对原 160 个源域包重放候选和匹配对照。'
    '另将已训练的整包臂复制到内存，在其中换成局部组掩码，保留其他权重和门控。'
    '改动 RMS 以接收包为分母，掩码换置输出差以整包模型正常输出 RMS 为分母。'
    '对齐 NMSE 使用同包源域 Clean 波形，独立 RMS 归一化并对齐整包常量相位。没有读取目标、识别器或 TX 标签。',
    '',
    '| 数据集 | 场景 | 路径 | 触发／满额包数 | 实际改动 RMS | 对齐 NMSE |',
    '|---|---|---|---:|---:|---:|',
]
details = []
for dataset, label in [('lora','LoRa'),('wisig','WiSig')]:
    data = json.loads((root/f'{dataset}-diagnose_context.json').read_text(encoding='utf-8'))
    assert data['n']==160 and data['targets']==data['TX_reads']==data['F_reads']==0
    with np.load(prior/dataset/'predictions.npz',allow_pickle=False) as before, np.load(root/dataset/'predictions.npz',allow_pickle=False) as after:
        assert np.array_equal(before['ids'],after['ids'])
        assert all(np.array_equal(before[v][:3],after[v][:3]) for v in views)
    for view, scene in views.items():
        draft = data['context_diagnostics'][view]
        for key, name in names.items():
            row = draft[key]
            lines.append(f"| {label} | {scene} | {name} | {row['activated']}／{row['fully_activated']} | "
                         f"{row['rms_edit']['median']:.5f} | {row['aligned_nmse']['median']:.4f} |")
    low = 'practical_low_urban'
    result = data['context_diagnostics'][low]
    global_risk = result['global_tf_prior']['aligned_nmse']['median']
    localized_risk = result['global_with_local_mask']['aligned_nmse']['median']
    difference = result['global_with_local_mask']['relative_change']['median']
    details.append(f"- {label} 低城区整包臂改用局部掩码后，输出改动 RMS 中位数为 {difference:.5f}，"
                   f"对齐 NMSE 由 {global_risk:.4f} 变为 {localized_risk:.4f}。该组波形只用作诊断。")
    groups = evidence['results'][dataset]
    misses = groups['all_controls_wrong'][low]
    gains = groups['corrected_when_all_controls_wrong']
    details.append(f"- {label} 三条既有基准共同错 {misses}/160 包，整包臂纠正 "
                   f"{gains['global_tf_prior'][low]} 包，局部臂纠正 {gains['local_tf_prior'][low]} 包。")
lines.extend(['',*details,'',
              'N607 通过源训练梯度检查、远端编译、单次归档比对和运行核验。'
              'dispatcher PID 4058757，LoRa GPU3 / PID 4059028，WiSig GPU0 / PID 4058964。'
              '两套冻结 checkpoint 均通过无 query 烟测。'])
old = report.read_text(encoding='utf-8')
if '## 整包上下文作用与共同错包' in old:
    raise ValueError('Result section already present')
report.write_text(old.rstrip()+'\n\n'+'\n'.join(lines)+'\n',encoding='utf-8')
