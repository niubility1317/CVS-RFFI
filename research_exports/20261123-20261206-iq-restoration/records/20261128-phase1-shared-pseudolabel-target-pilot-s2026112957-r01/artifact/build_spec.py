import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-scaledfrequency-target-pilot-s2026112957-r01'
new = '20261128-phase1-shared-pseudolabel-target-pilot-s2026112957-r01'
old_parent = '20261128-phase1-shared-scaledfrequency-gain-s2026112957-r01'
new_parent = '20261128-phase1-shared-pseudolabel-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace(old_parent, new_parent).replace('shared_scaledfrequency_target', 'shared_pseudolabel_target')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '源教师伪标签共同 MAP 的已曝光目标筛查'
x['description'] = '源 U 伪标签指导权重固定 1000 步后，复用已曝光同包开发样本进行 clean 与低城区配对测试。'
x['code']['commit'] = '642d71e053d871fbf8763d46a53768f762c38d34'
x['checkpoint']['initialization'] = 'Source-pseudolabel gain.pt and prior_last.pt, separately trained on lawful source U for fixed 1000 steps; no target training, threshold fitting or checkpoint selection.'
for row in x['rows']:
    row['method'] = 'Shared scaled-frequency MAP with source clean teacher pseudo-label guidance'
x['notes'] = [
    'Per dataset start target prediction when its fixed 1000-step source checkpoint freezes and an eligible GPU has capacity. Both datasets x two views x five readouts freeze before current-run independent truth scoring.',
    'Intentionally reuse previously exposed LoRa b200_2 200..399 and WiSig fullfusion 2000-position pilot; target scores and identities have been visible before this design. Reserve all unused packets for later replication/acceptance.',
    'Each dataset passes development screen only if low-urban net >=2 in each fixed half versus every available control and clean loss <=2 packets for every control. A pass here requires separately preregistered reserved-sample replication before formal expansion.',
    'Historical Full/Main, WiSig truth file and prior development results exposed; this is development testing. LoRa R69 adaptation is separately source trained, distinct from WiSig DURA v1.',
    'Frozen teacher pseudo-labels are generated only from clean source U, confidence threshold 0.95 and CE weight 0.2 fixed before training. U true TX, target IQ/truth/statistics never enter training or weight selection.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
