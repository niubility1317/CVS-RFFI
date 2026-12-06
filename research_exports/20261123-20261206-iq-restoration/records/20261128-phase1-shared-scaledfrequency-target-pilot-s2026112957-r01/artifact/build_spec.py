import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-fullfusion-target-pilot-s2026112957-r01'
new = '20261128-phase1-shared-scaledfrequency-target-pilot-s2026112957-r01'
old_parent = '20261128-phase1-shared-fullfusion-gain-s2026112957-r01'
new_parent = '20261128-phase1-shared-scaledfrequency-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace(old_parent, new_parent).replace('shared_fullfusion_target', 'shared_scaledfrequency_target')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同归一频率尺度 MAP 的已曝光目标筛查'
x['description'] = '固定源 U 第 1000 步权重后，复用完整融合法曾预测的同包开发样本进行 clean 与低城区配对测试。'
x['code']['commit'] = 'eb8dd1b4ead9dfbe2c547605b4ecbdf71e2afbf1'
x['data']['roles']['target_pilot'] = 'LoRa b200_2 positions 200..399; WiSig RX0/1-1 among the same fixed 2000 cross_rx positions from the prior fullfusion pilot.'
x['data']['physical_ids_ref'] = 'LoRa positions 200:400; WiSig exact previous fullfusion 2000 eligible positions, fixed before this candidate result.'
x['data']['exposure'] = 'Both current pilot pools were previously predicted and scored; prior results informed subsequent method design. Historical Full/Main and WiSig truth file also exposed. Development only; reserved acceptance excludes these and all earlier prediction pools.'
x['checkpoint']['initialization'] = 'Scaled-frequency gain.pt and prior_last.pt, separately trained on lawful source U for fixed 1000 steps; no target training, threshold fitting or checkpoint selection.'
for row in x['rows']:
    row['method'] = 'Shared real-frequency MAP relaxation with packet-length-scaled context and LoRa native amplitude'
    if row['row_id'] == 'lora':
        row['data_overrides']['selection'] = 'Previously exposed b200_2 fixed physical positions 200..399, exact same as earlier fullfusion target pilot'
    else:
        row['data_overrides']['selection'] = 'RX0/1-1 among same 2000 previously exposed fullfusion pilot positions'
x['notes'] = [
    'Per dataset, start target prediction when fixed 1000-step source checkpoint freezes and an eligible GPU has capacity. Both datasets x two views x five readouts freeze before current-run independent truth scoring.',
    'Intentionally reuse LoRa b200_2 200..399 and WiSig previous fullfusion 2000-position pilot; both pools and their truth/results were already exposed before this design. This conserves unexposed data for later replication and acceptance.',
    'Each dataset passes development screen only if low-urban net >=2 in each fixed half versus every available control and clean loss <=2 packets for every control. A pass on this exposed panel requires independently preregistered reserved-sample replication before formal expansion.',
    'Historical Full/Main, WiSig truth file and prior development results were exposed before candidate design; this is development evaluation. Exclude all pilot prediction IDs from later reserved acceptance.',
    'LoRa R69 adaptation was independently source trained, distinct from fixed WiSig DURA v1; original fixed WiSig checkpoint has no lawful matched LoRa transfer.',
    'No target IQ, labels, statistics or target results enter source training, threshold fitting or weight selection.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
