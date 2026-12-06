import datetime
import json
from pathlib import Path

root = Path('project:')
old = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
new = '20261129-phase1-shared-distill-relaxed-s2026112979-r01'
spec = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))
text = json.dumps(spec, ensure_ascii=False).replace(old, new)
text = text.replace('shared_scratch_relaxed_train', 'shared_distilled_train')
text = text.replace('2026112967', '2026112979').replace('2026112968', '2026112980').replace('2026112969', '2026112981')
record = json.loads(text)
record['display_name'] = '双教师蒸馏共同 DURA 实增益恢复器'
record['description'] = '源 U 通用扰动下，从头训练共享恢复器并保持各自同契约恢复教师和识别教师的身份信息。'
record['code']['commit'] = 'fcd35efcd75c01d72de4736718ab2e7751b21a54'
record['execution']['launch_command'] = record['execution']['launch_command'].replace(
    f'project:/local_artifacts/{new}/context.json',
    f'project:/local_artifacts/{old}/context.json')
record['data']['source_receivers'] = ['LoRa registered source U receivers', 'WiSig registered source U receivers']
record['data']['physical_ids_ref'] = 'registered source U pools; full target physical IDs fixed in separate formal run'
record['data']['exposure'] = 'Historical Full and previous formal target results exposed; new method fixed afterwards.'
record['checkpoint']['sources'].extend([
    {'ref': '20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01/frequency_inphase_native/model.pt', 'role': 'frozen LoRa restoration waveform teacher only'},
    {'ref': '20261021-phase1-restoration-R65-four-route-s2026092701-m4-r69/stage2/native_map_prior/final.pt', 'role': 'frozen WiSig DURA v1 waveform teacher only'}])
record['notes'] = [
    'Shared random-initialized packet-relaxed architecture; each dataset trains independently.',
    'Frozen restoration experts and default-head classifier provide source-only guidance; no teacher at inference.',
    'Previous target results exposed; this is developmental formal evaluation, not a pristine holdout.',
    'Methods, losses, full matrix and legal boundaries: docs/goals/SHARED_EXPERT_DISTILLATION_20261129.md.']
for row in record['rows']:
    row['method'] = 'Shared scratch physical real-gain restoration with source expert distillation'
    row['data_overrides']['training'] = 'source U generic paired simulation; same-contract frozen waveform and recognition teachers; no U TX, V or target'
record['registered_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
target = root / 'local_artifacts' / new / 'spec.json'
target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
