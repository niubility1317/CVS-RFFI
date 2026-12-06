import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-nativeanchor-gain-s2026112957-r01'
new = '20261128-phase1-shared-scaledfrequency-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_nativeanchor_run', 'shared_scaledfrequency_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同归一频率尺度的逐频 MAP 恢复'
x['description'] = '共同逐频 MAP 网络按包长调整卷积间距使归一频率覆盖一致，保留 LoRa 原生幅度输入，两数据集源 U 各训固定 1000 步。'
x['parent_run_ids'].append(old)
x['code']['commit'] = 'ed1b568af4f6d23f4b8a717fcd9ceea04509cd08'
for row in x['rows']:
    row['method'] = 'Shared real frequency MAP relaxation at equal normalized-frequency intervals'
x['notes'] = [
    'Hypothesis: a common real spectral-gain network should observe the same normalized-frequency separation across packet lengths; use convolution dilation 1 for 256 points and 32 for 8192 points, both covering 1/256 per dilation step.',
    'Same network parameter shapes and zero initialized final convolution, independent source U training per dataset. LoRa original-amplitude expert path and WiSig original normalization remain aligned between training and inference.',
    'Each source training ends at fixed step 1000 with frozen dataset-specific teacher, same source U simulation and objective. U TX truth, source V, target IQ, labels and statistics are excluded from training and weight selection.',
    'Earlier Full/Main and development target scores were exposed before proposal. The target development pilot intentionally reuses previously exposed same-packet IDs to conserve reserved test data; disclose exposure and require independent held-out replication before formal expansion.',
    'Prior 5% cap applies before the MAP solve; no final correction cap is claimed. LoRa historical real-gain expert retains teacher/soft-label ancestry.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
