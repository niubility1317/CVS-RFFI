import json
from pathlib import Path

root = Path('project:')
old = '20261128-phase1-shared-spectralmap-gain-s2026112957-r01'
new = '20261128-phase1-shared-nativeanchor-gain-s2026112957-r01'
folder = root / 'local_artifacts' / new
source = json.loads((root / 'automation_reports/CV-SincNet' / old / 'experiment.json').read_text(encoding='utf-8'))

def replace(value):
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    if isinstance(value, list):
        return [replace(v) for v in value]
    if isinstance(value, str):
        return value.replace(old, new).replace('shared_spectralmap_run', 'shared_nativeanchor_run')
    return value

x = replace(source)
x.pop('registered_at', None)
x['display_name'] = '共同逐频实增益 MAP 与 LoRa 原生幅度锚点'
x['description'] = 'LoRa 原生实增益专家收到原始逐包幅度，输出再归一化给共同逐频 MAP；WiSig 原路径保持。两侧源 U 各自训练 1000 步。'
x['parent_run_ids'].append(old)
x['code']['commit'] = '26779bd6d3f7f333178b5febfa7a54d9226456b7'
x['data']['roles']['validation'] = 'none in this source run; independently preregistered target pilot follows fixed terminal checkpoint'
x['data']['physical_ids_ref'] = 'lawful source U simulated clean/received pairs only; target IDs in separately preregistered pilot'
x['data']['exposure'] = 'previous source V and prior target development results exposed before this proposal; this run reads no V or target'
x['expected_artifacts'] = ['lora/gain.pt', 'wisig/gain.pt', 'lora/prior_last.pt', 'wisig/prior_last.pt', 'lora/fit.json', 'wisig/fit.json', 'state.json']
x['metrics_plan']['prediction_ref'] = None
x['metrics_plan']['scorer_ref'] = None
x['metrics_plan']['dimensions'] = ['dataset', 'source U simulation only', 'training and GPU costs']
for row in x['rows']:
    row['method'] = 'Shared real frequency MAP relaxation, LoRa native-amplitude expert adaptation'
    row['data_overrides'] = {'training': 'source U simulated received/clean, frozen dataset teacher, no U TX, source V or target'}
    row['scenario'] = ['source U simulated clean and practical scenes']
    row['expected_artifacts'] = ['gain.pt', 'prior_last.pt', 'fit.json']
x['notes'] = [
    'Hypothesis: LoRa raw expert consumes original packet amplitude, aligning the fusion anchor with the exact LoRa baseline; the shared physical and spectral networks continue to receive normalized packets.',
    'During source training, the input_scale removed for the shared objective is restored for LoRa expert evaluation and its output is re-normalized. Target inference uses gain(raw)/packet_scale. WiSig unchanged; both train/infer paths match.',
    'Shared real frequency MAP network, independent source-trained weights, frozen teachers, fixed 1000 updates, same loss and lawful checkpoints as predecessor; no target IQ/truth/statistics or U TX truth in training/weight selection.',
    'No source V prediction in this run. Prior source and target results were exposed before the proposal; independently preregistered target pilot excludes all prior prediction pools and discloses exposure.',
    'The 5% cap applies before the MAP solve and no final output cap is imposed. LoRa historical real-gain expert retains teacher/soft-label ancestry.'
]
(folder / 'spec.json').write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
(folder / 'context.json').write_text((root / 'local_artifacts' / old / 'context.json').read_text(encoding='utf-8'), encoding='utf-8')
