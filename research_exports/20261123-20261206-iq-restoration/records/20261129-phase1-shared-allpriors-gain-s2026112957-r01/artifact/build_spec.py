import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-pseudolabel-gain-s2026112957-r01'
new = '20261129-phase1-shared-allpriors-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_pseudolabel_run', 'shared_allpriors_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '三步 R17 先验联合共同逐频 MAP 恢复'
x['description'] = '保留各数据集冻结粗恢复和信道估计，联合训练三个 R17 展开先验及共同逐频 MAP，源 U 各训固定 1000 步。'
x['parent_run_ids'].append(old)
x['code']['commit'] = '28973a53e6c835a06512ccdd488e57e5c195bf04'
x['checkpoint']['initialization'] = '各自合法原 R17 三个先验全部解冻，粗恢复与信道估计保持冻结；共同频率增益零初始化。LoRa 原生实增益锚点、WiSig R17 锚点按先前源 V 固定，未使用目标成绩选权重。'
x['expected_artifacts'] = ['lora/gain.pt', 'wisig/gain.pt', 'lora/prior_last.pt', 'wisig/prior_last.pt', 'lora/prior_all.pt', 'wisig/prior_all.pt', 'lora/fit.json', 'wisig/fit.json', 'state.json']
for row in x['rows']:
    row['method'] = 'All three R17 priors and shared scaled-frequency MAP, source teacher pseudo-label guidance'
    row['optimizer'] = 'AdamW gain lr=0.0003, all three R17 priors lr=0.00001, weight_decay=0.0001, cosine factor 1 to 0.1'
    row['expected_artifacts'] = ['gain.pt', 'prior_last.pt', 'prior_all.pt', 'fit.json']
x['notes'] = [
    'Hypothesis: training all three unrolled priors jointly with the real frequency-gain fusion provides more capacity than adapting only the last prior, while maintaining each dataset lawful frozen coarse recovery and channel estimator.',
    'The output of updated R17 is bounded to 25% RMS difference from its frozen original R17 parent, versus earlier 1%; the real-gain fusion pre-solve cap remains 5% and final output has no separate cap. The bound is fixed before target access and not fitted to target.',
    'All three prior parameter sets are trainable from the corresponding lawful same-contract original R17, gain initialized from scratch. Same common network, native LoRa amplitude path and separately trained weights.',
    'Each dataset uses authorized frozen clean-source teacher soft KL plus source pseudo-label CE for confidence >=0.95, weight 0.2; U TX truth, source V, target IQ/truth/statistics do not enter training or checkpoint selection. Fixed 1000 steps.',
    'Prior Full/Main and earlier target development scores were exposed before proposal. Reuse previously exposed fullfusion target pilot; a pass requires independently preregistered reserved-sample replication before formal expansion.',
    'Source real-checkpoint smoke tests first/last prior, phase, gain and relaxation gradients; report training time, memory, pseudo-label acceptance and complete prior weights.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
