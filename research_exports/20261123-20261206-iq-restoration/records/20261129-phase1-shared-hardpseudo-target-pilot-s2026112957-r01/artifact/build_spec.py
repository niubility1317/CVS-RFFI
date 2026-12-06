import json
from pathlib import Path

root = Path('project:')
old = '20261129-phase1-shared-allpriors-target-pilot-s2026112957-r01'
new = '20261129-phase1-shared-hardpseudo-target-pilot-s2026112957-r01'
old_parent = '20261129-phase1-shared-allpriors-gain-s2026112957-r01'
new_parent = '20261129-phase1-shared-hardpseudo-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace(old_parent, new_parent).replace('shared_allpriors_target', 'shared_hardpseudo_target')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '困难源伪标签共同 MAP 的已曝光目标筛查'
x['description'] = '源 U 困难伪标签指导的三先验共同恢复固定 1000 步后，复用已曝光同包 clean 与低城区测试。'
x['code']['commit'] = '89bcf575f375251110b7b92d359d7edbfe84499b'
x['checkpoint']['initialization'] = 'Hard-pseudo gain.pt and prior_all.pt, separately trained on lawful source U for fixed 1000 steps; no target training, threshold fitting or checkpoint selection.'
for row in x['rows']:
    row['method'] = 'All R17 priors and shared scaled-frequency MAP with source teacher disagreement weighting'
x['notes'] = [
    'Per dataset start target prediction when its fixed 1000-step source checkpoint including all three priors freezes and an eligible GPU has capacity. Two datasets x two views x five readouts freeze before independent truth scoring.',
    'Intentionally reuse previously exposed LoRa b200_2 200..399 and WiSig fullfusion 2000-position pilot; scores and labels were exposed before design. Reserve unused packets for later replication/acceptance.',
    'Each dataset passes development screen only if low-urban net >=2 in each fixed half versus every available control and clean loss <=2 packets for each. A pass here requires separately preregistered reserved-sample replication before formal expansion.',
    'Historical Full/Main, WiSig truth file and earlier development results exposed. LoRa R69 adaptation is separately source trained, distinct from WiSig DURA v1.',
    'Training uses only source U, clean teacher soft targets and pseudo-labels; confidence 0.95, CE weight 0.2 and current-output disagreement multiplier 5 fixed before test. U true TX and target IQ/truth/statistics never enter training or weight selection.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
