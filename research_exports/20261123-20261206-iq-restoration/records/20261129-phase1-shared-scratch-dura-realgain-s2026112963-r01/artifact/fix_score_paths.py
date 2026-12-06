import json
from pathlib import Path

base = Path('project:/automation_reports/CV-SincNet')
entries = [
    ('20261129-phase1-shared-scratch-formal-score-s2026112963-r01', '20261129-phase1-shared-scratch-formal-s2026112963-r01', 'shared_scratch_score_dispatch'),
    ('20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01', '20261129-phase1-shared-scratch-relaxed-formal-s2026112967-r01', 'shared_scratch_relaxed_score_dispatch'),
]
remote = 'n607-project:'
for run, predictions, module in entries:
    path = base/run/'experiment.json'
    spec = json.loads(path.read_text(encoding='utf-8'))
    local = f'project:/local_artifacts/{run}'
    for row in spec['rows']:
        row['data_overrides']['prediction_source'] = predictions
        if row['row_id'] == 'lora':
            row['output_root'] = f'{local}/local/lora'
            row['log_path'] = f'{local}/local-watcher.log'
            row['command'] = (f'python -m experiments.pamf_lora_main.{module} watch-local '
                              f'--ssh-config project:/tools/n607_ssh_config --local-root {local}/local '
                              '--dataset "F:/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" '
                              f'--exposure-file project:/local_artifacts/shared_formal_exposure.json --prediction-remote {remote}/runs/{predictions}')
        else:
            row['log_path'] = f'{remote}/runs/{run}/wisig-score.log'
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
