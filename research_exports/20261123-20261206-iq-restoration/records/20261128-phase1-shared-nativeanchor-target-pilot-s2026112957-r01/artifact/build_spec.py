import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-spectralmap-target-pilot-s2026112957-r01'
new = '20261128-phase1-shared-nativeanchor-target-pilot-s2026112957-r01'
old_parent = '20261128-phase1-shared-spectralmap-gain-s2026112957-r01'
new_parent = '20261128-phase1-shared-nativeanchor-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return (value.replace(old, new).replace(old_parent, new_parent)
                .replace('shared_spectralmap_target', 'shared_nativeanchor_target')
                .replace('800..999', '1000..1199').replace('800:1000', '1000:1200'))
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同逐频 MAP 原生幅度锚点目标小规模测试'
x['description'] = '固定源 U 第 1000 步权重后，在历史预测池之外固定目标包进行 clean 和低城区配对测试。'
x['code']['commit'] = '284e9b8fa40bbc630af09296d20d132c7d1ec689'
x['data']['roles']['target_pilot'] = 'LoRa b200_2 positions 1000..1199; WiSig RX0/1-1 among 2000 fixed evenly spaced positions excluding all six earlier target prediction pools.'
x['data']['physical_ids_ref'] = 'LoRa positions 1000:1200; WiSig excludes initial consecutive and linspace pools plus fullfusion, directmap, relaxedmap and spectralmap 2000-position pools, then selects 2000 equally spaced eligible positions.'
x['data']['exposure'] = 'Current positions exclude earlier prediction pools. Historical Full/Main, WiSig truth file and earlier development results were already exposed before candidate design. Development testing, not blind final acceptance.'
x['checkpoint']['initialization'] = 'Native-anchor gain.pt and prior_last.pt trained independently on lawful source U for fixed 1000 steps, without target training, threshold fitting, or weight selection.'
for row in x['rows']:
    row['method'] = 'Shared real-frequency MAP with LoRa native-amplitude expert adaptation'
    if row['row_id'] == 'lora':
        row['data_overrides']['selection'] = 'b200_2 fixed physical positions 1000..1199, excluding earlier positions 0..999'
    else:
        row['data_overrides']['selection'] = 'RX0/1-1 among 2000 fixed equally spaced indices excluding all six prior prediction pools'
x['notes'] = [
    'Per dataset start target prediction once its fixed 1000-step source checkpoint freezes and an eligible GPU has capacity. Two datasets x two views x five readouts freeze completely before independent truth scoring.',
    'LoRa b200_2 positions 1000..1199; WiSig 2000 equally spaced cross_rx positions excluding six previous prediction pools, only RX0/1-1 scored.',
    'Each dataset passes only if low-urban net >=2 in each fixed half versus every available control and clean loss <=2 packets for every control. Report paired changes, confidence intervals, TX/day and exposure.',
    'Historical Full/Main, WiSig truth file and earlier development results exposed before this candidate. This is development evaluation. Exclude every pilot prediction ID from later reserved acceptance.',
    'LoRa R69 architecture adaptation was independently source trained, distinct from fixed WiSig DURA v1; original fixed WiSig checkpoint has no lawful matched LoRa transfer.',
    'No target IQ, labels, statistics or target results enter source training, threshold fitting or weight selection.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
