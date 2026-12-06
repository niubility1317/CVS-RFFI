import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-fullfusion-gain-s2026112957-r01'
new = '20261128-phase1-shared-directmap-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_fullfusion_run', 'shared_directmap_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同相位与实增益先验直接进入 DURA 物理求解'
x['description'] = '预先固定 1000 步各自源 U 教师指导训练，融合先验直接进入两步 MAP 求解；两个数据集共享核心、分别训练。'
x['parent_run_ids'].append(old)
x['code']['commit'] = '7768b3281ae81bd4b3a13612e995d3728ad15e06'
x['checkpoint']['selection_rule'] = 'Fixed terminal step 1000, irrespective of source V. Source V is descriptive reference only; actual target pilot will be separately preregistered before access. No target IQ, labels, statistics, or source V are used to train or select weights.'
x['metrics_plan']['scorer_ref'] = 'experiments/pamf_lora_main/shared_dura_realgain_run.py'
for row in x['rows']:
    row['method'] = 'Shared packet phase and real frequency gain followed by direct two-step physical MAP output'
x['notes'] = [
    'Predeclared falsifiable hypothesis: using the actual two-step weighted MAP output of the fused prior may preserve useful physical correction discarded by subtracting the anchor MAP and adding the difference to the anchor.',
    'Same source-trained experts, zero initialized shared fusion, last R17 prior and input normalization as the previous fullfusion candidate. LoRa and WiSig have separately trained weights and source contracts.',
    '5% RMS cap applies to the gain/phase fusion prior before solving; the final physical MAP output has no corresponding output cap. The R17 prior change has a separate 1% cap.',
    'Same fixed 1000 source U updates and teacher KL/waveform/clean preservation objective; no target IQ, truth or statistics, source V, or U TX truth in training or weight selection.',
    'Earlier target and source V results already visible when this structure was proposed. Source V is descriptive only. An independently preregistered, disjoint target pilot is required for any promotion.',
    'The LoRa real-gain parent has historical teacher/soft-label ancestry; WiSig uses its own source-trained real-gain expert. No checkpoint transfer between datasets.',
    'Protocol and technical stop rules preserve partial results and other owner processes. Additional GPU memory and end-to-end inference costs must be reported.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
