import json
from pathlib import Path

local = Path(__file__).resolve().parent
report = Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-preamble-phase-s2026113157-r01/report.md')
root = local/'readback'
lines = [
    '## 接收相位与隔离参考',
    '',
    '在评分完成后，用同一批源域包重放接收端相位估计和隔离参考。'
    '公式使用每相邻重复的相位二阶差分，再对相干度和一致性加权。'
    '下表相位使用每重复间隔平方的弧度，改动 RMS 以整包接收 RMS 为分母。'
    '参考分支使用相同的校相形状、限幅和接收端门控。它只检验在该修正家族里引入配对参考是否提高识别。',
    '',
    '| 数据集 | 低城区门控打开 | 两种估计同符号 | 接收／参考绝对系数中位数 | 接收／参考改动 RMS 中位数 |',
    '|---|---:|---:|---:|---:|',
]
for dataset, label in [('lora','LoRa'),('wisig','WiSig')]:
    data = json.loads((root/f'{dataset}-diagnose_phase.json').read_text(encoding='utf-8'))
    assert data['n']==160 and data['targets']==data['F_reads']==data['TX_reads']==0
    low = data['phase_diagnostics']['practical_low_urban']
    lines.append(f"| {label} | {low['gate_active']}/160 | {low['curvature_sign_agree']}/{low['gate_active']} | "
                 f"{low['receive_curve']['median']:.5f}／{low['reference_curve']['median']:.5f} | "
                 f"{low['observable_edit']['median']:.5f}／{low['reference_edit']['median']:.5f} |")
lines.extend([
    '',
    '校相＋DURA 在两套数据都没有低城区净收益。LoRa 的两条 DURA 路径逐包一致，'
    'WiSig 有 1 包改对、1 包改错。两套 Clean 保持与本轮匹配的 DURA 一致。'
    '独立 Clean 参考单独校相较直通净增 LoRa 2 包、WiSig 0 包。'
    '该受限诊断未支持将残余二次相位作为优先恢复误差。幅度、相位噪声、频率选择性或不同时间区间的失真仍待验证。',
    '',
    '本面板 LoRa 直通、旧 DURA、旧实增益合计仍有 48/160 包全错。即使用真值在已有三个输出中逐包选择，'
    '低城区也只有 112/160。该上界仅适用于本面板和三条现有输出。'
    '它显示提高该面板识别率需要纠正三条路线共同失败的一部分物理包。'
    '本轮没有方法晋级，未访问 Full 目标。',
    '',
    'N607 发布单次归档 SHA 核对与远端编译通过。dispatcher PID 4012550，LoRa 预测 PID 4012575，WiSig 预测 PID 4012570。'
    '两套真实 checkpoint 无 query 烟测通过，独立评分输出和预测冻结凭据已归档。',
])
text = report.read_text(encoding='utf-8')
if '## 接收相位与隔离参考' in text:
    raise ValueError('Result diagnostics already appended')
report.write_text(text.rstrip()+'\n\n'+'\n'.join(lines)+'\n',encoding='utf-8')
