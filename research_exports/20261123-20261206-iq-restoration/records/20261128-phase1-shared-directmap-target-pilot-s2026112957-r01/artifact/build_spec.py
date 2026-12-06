import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-fullfusion-target-pilot-s2026112957-r01'
new = '20261128-phase1-shared-directmap-target-pilot-s2026112957-r01'
old_parent = '20261128-phase1-shared-fullfusion-gain-s2026112957-r01'
new_parent = '20261128-phase1-shared-directmap-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return (value.replace(old, new).replace(old_parent, new_parent)
                .replace('shared_fullfusion_target', 'shared_directmap_target')
                .replace('200..399', '400..599').replace('200:400', '400:600'))
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同直接 MAP 恢复目标域小规模测试'
x['description'] = '固定源 U 第 1000 步权重后，在此前预测池之外固定目标包做 clean 和低城区配对测试。'
x['code']['commit'] = '047382821fc703138581e530d5bf408b762cabca'
x['data']['roles']['target_pilot'] = ('LoRa b200_2 physical positions 400..599; WiSig RX0/1-1 among 2000 equally spaced positions after excluding all three prior target prediction pools.')
x['data']['physical_ids_ref'] = ('LoRa positions 400:600; WiSig cross_rx positions exclude first 2000, initial 2000 linspace positions, and fullfusion 2000 sampled positions; sample 2000 evenly across the remainder.')
x['data']['exposure'] = ('Fixed current sample positions disjoint from all previous task target prediction pools. Historical Full/Main and earlier development scores were exposed before candidate design; WiSig truth file was previously loaded. Development pilot, not blind final acceptance.')
x['checkpoint']['initialization'] = 'Direct MAP gain.pt and prior_last.pt, independently source-U trained for exactly 1000 steps; no target-based training, threshold fitting or checkpoint selection.'
x['execution']['gpu_policy'] = 'N607 GPU4/6 each >=8192 MiB free; launch each target row promptly after its independent source checkpoint freezes, preserving other owners.'
for row in x['rows']:
    row['method'] = 'Shared phase and real-frequency gain prior with direct two-step physical MAP output'
    if row['row_id'] == 'lora':
        row['data_overrides']['selection'] = 'b200_2 fixed physical positions 400..599, excluding previous positions 0..399'
    else:
        row['data_overrides']['selection'] = 'RX0/1-1 among 2000 fixed evenly sampled indices excluding all three prior prediction pools'
x['notes'] = [
    'Target pilot uses the separately source-frozen direct MAP candidate after exactly 1000 updates; each row starts when its source checkpoint freezes and one preregistered GPU has capacity.',
    'All five readouts and both views for both datasets must be frozen before independent scorer reads labels; clean and practical_low_urban only.',
    'Fixed LoRa b200_2 positions 400..599 and fixed WiSig 2000 blind cross_rx positions excluding all three earlier target prediction pools; WiSig RX0/1-1 only scored.',
    'Each dataset passes only if hard-scene net >=2 in each fixed half versus every available control and clean loss <=2 packets for every control. Confidence intervals and all TX/day groups are reported.',
    'Earlier target results, historical Full/Main and WiSig truth file were exposed before this test; this is development evaluation, never an independent blind acceptance claim. Exclude every pilot prediction ID from later reserved acceptance.',
    'LoRa R69 architecture adaptation is independently source-trained and distinct from fixed WiSig DURA v1. Original fixed WiSig checkpoint has no lawful matched LoRa transfer.',
    'No target IQ, labels, statistics or target results enter source training, threshold fitting or checkpoint selection.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
