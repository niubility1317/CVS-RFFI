import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-directmap-gain-s2026112957-r01'
new = '20261128-phase1-shared-relaxedmap-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_directmap_run', 'shared_relaxedmap_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同逐包门控相位、实增益与 DURA 松弛求解'
x['description'] = '共同逐包门控依据物理残差、MAP 修正和方差调节物理输出；两个数据集合法源 U 各自固定 1000 步教师指导训练。'
x['parent_run_ids'].append(old)
x['code']['commit'] = 'b31578f5e8862f9b5d62823e392ee3fef65e65f7'
for row in x['rows']:
    row['method'] = 'Shared packet phase and real gain prior with packet-conditioned MAP relaxation'
x['notes'] = [
    'Hypothesis: learn a per-packet relaxation between fused prior and the two-step weighted MAP solution using only current-packet normalized residual, correction, and channel variance; this can avoid a full observation-driven correction when source training learns it harms identity.',
    'The final sigmoid starts at sigmoid(-2) by fixed initialization; all gate weights train only on source U. No target statistics determine coefficients, initialization, checkpoints or thresholds.',
    'The prior uses the same shared phase/real gain components and 5% pre-solve correction cap; the final MAP-relaxed signal has no final output cap. The R17 prior difference has a separate 1% cap.',
    'Both datasets use separately trained weights, original same-contract R17 and real-gain experts, the same source-U loss and fixed 1000 steps. Source teachers provide clean soft distributions; U true TX, source V, and target IQ/truth/statistics are never training inputs.',
    'Earlier development target results including direct MAP failure were visible before proposing this candidate; planned new target sample positions will exclude every prior prediction pool. Source V is descriptive only and cannot replace real test performance.',
    'Historical LoRa real-gain teacher/soft-label ancestry remains disclosed. Full-path inference cost and total parameters require measurement.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
