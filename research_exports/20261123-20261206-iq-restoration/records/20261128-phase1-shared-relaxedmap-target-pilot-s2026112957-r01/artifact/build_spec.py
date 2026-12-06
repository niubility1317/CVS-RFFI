import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-directmap-target-pilot-s2026112957-r01'
new = '20261128-phase1-shared-relaxedmap-target-pilot-s2026112957-r01'
old_parent = '20261128-phase1-shared-directmap-gain-s2026112957-r01'
new_parent = '20261128-phase1-shared-relaxedmap-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return (value.replace(old, new).replace(old_parent, new_parent)
                .replace('shared_directmap_target', 'shared_relaxedmap_target')
                .replace('400..599', '600..799').replace('400:600', '600:800'))
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同逐包门控 MAP 松弛恢复目标小规模测试'
x['description'] = '固定源 U 第 1000 步权重后，在历史预测池之外固定目标包进行 clean 和低城区配对测试。'
x['code']['commit'] = '7370747014ac8d60a90ee37bedd853149682154e'
x['data']['roles']['target_pilot'] = 'LoRa b200_2 positions 600..799; WiSig RX0/1-1 among 2000 fixed evenly spaced positions excluding all four earlier target prediction pools.'
x['data']['physical_ids_ref'] = 'LoRa positions 600:800; WiSig excludes initial consecutive and linspace pools plus fullfusion and directmap 2000-position pools, then selects 2000 equally spaced eligible positions.'
x['data']['exposure'] = 'Current positions exclude prior prediction pools. Historical Full/Main, WiSig truth file, and earlier development results already exposed before candidate design. Development testing, not blind final acceptance.'
x['checkpoint']['initialization'] = 'Relaxed MAP gain.pt and prior_last.pt trained independently on lawful source U for fixed 1000 steps, without target training, threshold fitting, or weight selection.'
for row in x['rows']:
    row['method'] = 'Shared packet phase and real frequency gain with packet-conditioned MAP relaxation'
    if row['row_id'] == 'lora':
        row['data_overrides']['selection'] = 'b200_2 fixed physical positions 600..799, excluding earlier positions 0..599'
    else:
        row['data_overrides']['selection'] = 'RX0/1-1 among 2000 fixed equally spaced indices excluding all four prior prediction pools'
x['notes'] = [
    'Per dataset, start target prediction once its fixed 1000-step source checkpoint freezes and an eligible GPU has capacity. Two datasets x two views x five readouts freeze completely before independent truth scoring.',
    'LoRa b200_2 positions 600..799; WiSig 2000 equally spaced cross_rx positions after excluding four previous target prediction pools, only RX0/1-1 scored.',
    'Each dataset passes only if low-urban net >=2 in each fixed half versus every available control and clean loss <=2 packets for every control. Report paired changes, confidence intervals, TX/day and exposure.',
    'Historical Full/Main, WiSig truth file and earlier development results exposed before this candidate. This is development evaluation. Exclude every pilot prediction ID from later reserved acceptance.',
    'LoRa R69 architecture adaptation was independently source trained, distinct from fixed WiSig DURA v1; original fixed WiSig checkpoint has no lawful matched LoRa transfer.',
    'No target IQ, labels, statistics or target results enter source training, threshold fitting or weight selection.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
