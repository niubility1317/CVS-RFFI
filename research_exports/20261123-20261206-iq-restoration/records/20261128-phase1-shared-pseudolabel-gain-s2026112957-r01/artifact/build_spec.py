import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-scaledfrequency-gain-s2026112957-r01'
new = '20261128-phase1-shared-pseudolabel-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_scaledfrequency_run', 'shared_pseudolabel_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '源教师伪标签指导的共同逐频 MAP 恢复'
x['description'] = '共同逐频 MAP 在原源 U 教师 KL 损失上加入高置信 clean 伪标签 CE；各数据集独立固定 1000 步。'
x['parent_run_ids'].append(old)
x['code']['commit'] = 'ca35f3d673857e53b2171ccf158f9396611066d3'
for row in x['rows']:
    row['method'] = 'Shared scaled-frequency MAP with source clean teacher pseudo-label CE'
x['notes'] = [
    'Hypothesis: reinforce the identity decision of high-confidence clean-source teacher predictions when restoring simulated interference; supplement teacher KL with CE on source-U pseudo-labels.',
    'Frozen dataset teacher supplies argmax pseudo-label when clean-source softmax confidence >=0.95; weighted CE factor 0.2. Both fixed before training and not fitted to any target data. No accepted pseudo-label yields a finite zero loss.',
    'Teacher is LoRa W24 E104 or WiSig Tri-SIG-TIME SSL F0 default head. Source U true TX remains hidden. The fit proof records accepted/exposed pseudo-label counts including one smoke batch; same teacher forwards as predecessor.',
    'Same shared packet-length-scaled real spectral MAP model, LoRa original-amplitude expert, source U simulation, independent source weights, and 1000-step terminal freeze. No source V, target IQ/truth/statistics in training or weight selection.',
    'Earlier Full/Main and prior development target scores exposed before proposal. Reuse the already-exposed fullfusion development sample for target screen to protect unexposed reserve; a development pass requires independent reserved-sample replication before formal expansion.',
    'The pre-solve prior has a 5% cap; no final output cap is claimed. LoRa expert retains historical teacher/soft-label ancestry.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
