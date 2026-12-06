import datetime
import json
from pathlib import Path

root = Path('project:')
old = '20261129-phase1-shared-distill-relaxed-s2026112979-r01'
new = '20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02'
spec = json.loads((root / 'local_artifacts' / old / 'spec.json').read_text(encoding='utf-8'))
text = json.dumps(spec, ensure_ascii=False).replace(old, new)
text = text.replace('shared_distilled_train publish', 'shared_distilled_wisig_retry publish')
record = json.loads(text)
record['display_name'] = 'WiSig 双教师蒸馏加载顺序技术替代'
record['description'] = '替代 WiSig 首步模块路径错误；保留原 LoRa 健康训练，种子、预算与方法不变。'
record['code']['commit'] = '2cf4ee57721105e369b13b812322dc4a5cc90627'
record['execution']['gpu_policy'] = 'N607 GPU 0, at least 8192 MiB free, one run worker'
record['checkpoint']['sources'] = [x for x in record['checkpoint']['sources'] if 'LoRa' not in x['ref'] and 'lora' not in x['ref']]
record['data']['dataset'] = 'WiSig/ManySig Main'
record['data']['source_receivers'] = ['WiSig registered source U receivers']
record['rows'] = [x for x in record['rows'] if x['row_id'] == 'wisig']
record['expected_artifacts'] = ['wisig/model.pt', 'wisig/fit.json', 'state.json']
record['notes'].append('Technical replacement of failed WiSig row in ' + old + '; LoRa stays in original run.')
record['registered_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
(root / 'local_artifacts' / new / 'spec.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
