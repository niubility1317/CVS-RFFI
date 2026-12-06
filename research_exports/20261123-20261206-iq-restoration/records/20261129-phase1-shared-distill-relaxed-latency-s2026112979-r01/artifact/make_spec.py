import datetime
import json
from pathlib import Path

root = Path('project:')
old = '20261129-phase1-shared-scratch-relaxed-latency-s2026112967-r01'
new = '20261129-phase1-shared-distill-relaxed-latency-s2026112979-r01'
old_parent = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
parent = '20261129-phase1-shared-distill-relaxed-s2026112979-r01'
retry = '20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02'
spec = json.loads((root/'automation_reports/CV-SincNet'/old/'experiment.json').read_text(encoding='utf-8'))
text = json.dumps(spec, ensure_ascii=False).replace(old, new).replace(old_parent, parent)
text = text.replace('shared_scratch_relaxed_latency', 'shared_distilled_latency')
text = text.replace('2026112967', '2026112979').replace('2026112968', '2026112980').replace('2026112969', '2026112981')
record = json.loads(text)
record['display_name'] = '双教师蒸馏共同恢复单包时延'
record['code']['commit'] = 'de6e0f2a48033718d815814cd99247a60f22e43f'
record['execution']['launch_command'] = record['execution']['launch_command'].replace(
    f'project:/local_artifacts/{new}/context.json', f'project:/local_artifacts/{old_parent}/context.json')
record['checkpoint']['sources'] = [parent, retry]
record['parent_run_ids'] = [parent, retry]
record['checkpoint']['contract_check_ref'] = 'docs/goals/SHARED_EXPERT_DISTILLATION_20261129.md'
record['notes'] = ['LoRa uses original source run; WiSig uses the equivalent import-order technical replacement.',
                   'Source-only parity and latency after both weights freeze; no target or truth.']
record['registered_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
(root/'local_artifacts'/new/'spec.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
