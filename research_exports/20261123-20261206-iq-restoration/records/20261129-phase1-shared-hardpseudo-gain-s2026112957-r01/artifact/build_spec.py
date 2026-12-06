import json
from pathlib import Path

root = Path('project:')
old = '20261129-phase1-shared-allpriors-gain-s2026112957-r01'
new = '20261129-phase1-shared-hardpseudo-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_allpriors_run', 'shared_hardpseudo_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '困难源伪标签加权的三先验共同 MAP 恢复'
x['description'] = '在共同逐频 MAP 与三先验训练中，对源 U 高置信 clean 教师标签下恢复输出错误的样本加权，固定 1000 步。'
x['parent_run_ids'].append(old)
x['code']['commit'] = '1897e5c3137aec6f590fb621a65127cd1f6c6e6f'
for row in x['rows']:
    row['method'] = 'All R17 priors and shared scaled-frequency MAP with source teacher disagreement weighting'
x['notes'] = [
    'Hypothesis: emphasizing source simulated examples whose current restored prediction disagrees with a high-confidence clean teacher pseudo-label can focus identity-preserving restoration on difficult cases.',
    'Pseudo-label from frozen clean-source U teacher if confidence >=0.95; CE weight 0.2 and a fixed 5x multiplier when current restored prediction disagrees with the pseudo-label. Wrong/correct decision is detached; normalized by accepted count, global gradient clipping 1.',
    'The threshold and weights were fixed before target test. Each dataset uses its own authorized frozen teacher, source U only, U TX truth hidden. Target IQ, labels, statistics and source V do not enter training or weight selection.',
    'Same three source R17 priors, 25% difference bound, frozen coarse/action, shared scaled-frequency MAP, LoRa original-amplitude expert, same 1000-step budget and separate source weights as matched prior candidate.',
    'fit.json records pseudo-label exposures, accepted count and accepted current-output disagreement count including one smoke batch. Report teacher cost and memory.',
    'Prior Full/Main and development target scores were exposed before proposal; reuse already-exposed fullfusion target pilot to preserve unused samples. A development pass requires independently preregistered reserved-sample replication before full expansion.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
