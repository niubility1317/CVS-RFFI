import json
import shutil
from pathlib import Path

repo = Path('n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo')
old_runs = ['20261129-phase1-shared-jointfailure-formal-s2026112957-r03',
            '20261129-phase1-shared-jointfailure-formal-score-s2026112957-r01']
runs = ['20261129-phase1-shared-scratch-formal-s2026112963-r01',
        '20261129-phase1-shared-scratch-formal-score-s2026112963-r01']
modules = ['shared_scratch_formal', 'shared_scratch_score_dispatch']
parent = '20261129-phase1-shared-scratch-dura-realgain-s2026112963-r01'
local_root = Path('project:/local_artifacts')
remote = 'n607-project:'
context = local_root/parent/'context.json'
for index, (old, run, module) in enumerate(zip(old_runs, runs, modules, strict=True)):
    spec = json.loads((repo/'automation_reports/CV-SincNet'/old/'experiment.json').read_text(encoding='utf-8'))
    local = local_root/run
    spec.update(run_id=run, display_name='从头训练共同恢复正式预测' if index == 0 else '从头训练共同恢复独立评分',
                description='固定随机初始化源训练末步，七景正式同包预测。' if index == 0 else '所有七景预测冻结后独立 truth-last 评分。',
                parent_run_ids=[parent, old_runs[0]] if index == 0 else [runs[0]])
    spec.pop('registered_at', None)
    spec['code'].update(commit='e985f8104dbd433102a0a21bd476f127dc24a038', cwd=f'{remote}/releases/{run}-release')
    spec['checkpoint'] = {'initialization': 'Dataset-specific fixed scratch-trained final step 10000',
                          'sources': [{'ref': parent, 'role': 'candidate'},
                                      {'ref': old_runs[0], 'role': 'same-packet frozen controls'}],
                          'selection_rule': 'Fixed final source step; no target or source V selection.'}
    spec['execution'].update(remote_run_root=f'{remote}/runs/{run}', remote_log_root=f'{remote}/runs/{run}',
        local_artifact_root=local.as_posix(), gpu_policy='N607 GPU 3/7 >=8192 MiB each' if index == 0 else 'CPU only; WiSig N607, LoRa local Windows',
        launch_command=f'python -m experiments.pamf_lora_main.{module} publish --repo {repo.as_posix()} --output {local.as_posix()}/release --context {local.as_posix()}/context.json --ssh-config project:/tools/n607_ssh_config')
    spec['notes'] = ['Fixed full matrix and source-final checkpoint before target truth: docs/goals/SHARED_SCRATCH_FORMAL_20261129.md.',
                     'LoRa native channel and WiSig registered views match existing control predictions; independent truth-last scoring.',
                     'Historical Full/Main and earlier task development samples are exposed; report all and development-excluded subsets.']
    spec['metrics_plan']['prediction_ref'] = f'{remote}/runs/{runs[0]}'
    for row in spec['rows']:
        name = row['row_id']
        row.update(method='Scratch DURA and real-gain candidate plus matched controls' if index == 0 else 'Independent truth-last scratch formal scoring',
                   config_ref=f'experiments/pamf_lora_main/{module}.py',
                   resolved_config_ref=f'{remote}/releases/{run}-release/runtime.json',
                   output_root=f'{remote}/runs/{run}/{name}', log_path=f'{remote}/runs/{run}/{name}-worker.log',
                   command=f'python -u -m experiments.pamf_lora_main.{module} '+('worker' if index == 0 else 'dispatch')+f' {remote}/releases/{run}-release/runtime.json'+(f' {name}' if index == 0 else ''),
                   budget_ref='Full seven-view registered matrix; fixed source-final checkpoint',
                   expected_artifacts=['complete.json'] if index == 0 else ['scores.json'])
        row['seeds'].update(model=2026112963, data=2026112965, augmentation=2026112964)
    spec['expected_artifacts'] = ['lora/complete.json', 'wisig/complete.json', 'state.json'] if index == 0 else ['wisig/scores.json', 'local/lora/scores.json', 'state.json']
    (local/'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    shutil.copyfile(context, local/'context.json')
