import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-relaxedmap-gain-s2026112957-r01'
new = '20261128-phase1-shared-spectralmap-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_relaxedmap_run', 'shared_spectralmap_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同逐频实增益与 DURA MAP 求解松弛'
x['description'] = '对共同先验的 MAP 物理修正使用逐频实数松弛增益；两个数据集合法源 U 各自固定 1000 步教师指导训练。'
x['parent_run_ids'].append(old)
x['code']['commit'] = 'c6f9c415713f260789626c8770d47b302f10762b'
for row in x['rows']:
    row['method'] = 'Shared packet phase and real-gain prior with real per-frequency MAP relaxation'
x['notes'] = [
    'Hypothesis: replace a single packet-wide MAP relaxation with learned real per-frequency attenuation; preserve useful corrections in individual frequencies while limiting other frequencies.',
    'Each frequency weight is sigmoid of shared convolution over current received, prior, MAP-correction and action-adjoint residual spectral powers plus per-packet variance. The gain initializes at sigmoid(-2), and is learned exclusively from source U.',
    'The prior uses the same shared phase/real-gain components and 5% pre-solve correction cap; final frequency-weighted MAP output has no final output cap. The R17 prior difference has separate 1% cap.',
    'Both datasets use separate trained weights, original same-contract R17 and real-gain experts, the same source-U teacher loss and fixed 1000 steps; no U TX truth, source V, target IQ/truth/statistics enter training or weight selection.',
    'Prior Full/Main and development target results were exposed before proposal. Target pilot must use fixed IDs disjoint from every previous prediction pool and disclose the exposure. Source V is descriptive only.',
    'LoRa real-gain historical teacher/soft-label ancestry remains disclosed; full inference cost and parameters require measurement.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
