import json
import shutil
from pathlib import Path

repo = Path('n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo')
root = Path('project:/local_artifacts')
old = ['20261129-phase1-shared-scratch-formal-s2026112963-r01',
       '20261129-phase1-shared-scratch-formal-score-s2026112963-r01']
runs = ['20261129-phase1-shared-scratch-relaxed-formal-s2026112967-r01',
        '20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01']
modules = ['shared_scratch_relaxed_formal', 'shared_scratch_relaxed_score_dispatch']
parent = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
baseline = '20261129-phase1-shared-jointfailure-formal-s2026112957-r03'
remote = 'n607-project:'
for index, (old_run, run, module) in enumerate(zip(old, runs, modules, strict=True)):
    spec = json.loads((root/old_run/'spec.json').read_text(encoding='utf-8'))
    local = root/run
    spec.update(run_id=run, display_name='逐包松弛融合从头训练正式预测' if index == 0 else '逐包松弛融合独立正式评分',
                description='固定两数据集各自从头训练末步，执行七景正式预测。' if index == 0 else '两数据集七景全部冻结后独立连接真值。',
                parent_run_ids=[parent, baseline] if index == 0 else [runs[0]])
    spec['code'].update(commit='9f58bb26e31124ade69b5bfdddfe859a5c7c5c2f', cwd=f'{remote}/releases/{run}-release')
    spec['data']['roles'] = {'train': 'none; frozen source checkpoint', 'target_test': 'all registered target packets, seven views'}
    spec['permissions']['claim_scope'] = 'Test-only target IQ for fixed source-final candidate; no target data used for training or checkpoint selection; truth opens after all predictions freeze.'
    spec['checkpoint'] = {'initialization': 'Dataset-specific fixed random-initialized scratch-relaxed source final step 10000',
                          'sources': [{'ref': parent, 'role': 'candidate'}, {'ref': baseline, 'role': 'same-packet frozen controls'}],
                          'selection_rule': 'Fixed final source step; no source V or target selection.'}
    spec['execution'].update(remote_run_root=f'{remote}/runs/{run}', remote_log_root=f'{remote}/runs/{run}',
        local_artifact_root=local.as_posix(), gpu_policy='N607 GPU 3/7 >=8192 MiB each' if index == 0 else 'CPU only; WiSig N607, LoRa local Windows',
        launch_command=f'python -m experiments.pamf_lora_main.{module} publish --repo {repo.as_posix()} --output {local.as_posix()}/release --context {local.as_posix()}/context.json --ssh-config project:/tools/n607_ssh_config')
    spec['notes'] = ['Pre-registered fixed full matrix: docs/goals/SHARED_SCRATCH_RELAXED_FORMAL_20261129.md.',
                     'Candidate predictions are newly calculated; only four matched control rows are reused after the prior formal matrix freezes.',
                     'Historical Full/Main and prior task target pilot outcomes were exposed; prior full fusion formal scores were not yet read when this method was fixed.']
    spec['metrics_plan']['prediction_ref'] = f'{remote}/runs/{runs[0]}'
    for row in spec['rows']:
        name = row['row_id']
        row.update(method='Scratch packet-relaxed DURA real-gain candidate and matched controls' if index == 0 else 'Independent truth-last scratch-relaxed formal scoring',
                   config_ref=f'experiments/pamf_lora_main/{module}.py',
                   resolved_config_ref=f'{remote}/releases/{run}-release/runtime.json',
                   data_overrides={'selection': 'all registered test physical packets',
                                   'candidate': 'new scratch-relaxed predictions',
                                   'control_reuse': 'four matched rows from fully frozen jointfailure formal matrix',
                                   'truth_open': 'only after both full datasets and all seven views frozen'},
                   seed_notes='Model seed 2026112967, source U choice +2, source augmentation +1; no support.',
                   output_root=f'{remote}/runs/{run}/{name}' if index == 0 or name == 'wisig' else f'{local.as_posix()}/local/lora',
                   log_path=f'{remote}/runs/{run}/{name}-worker.log' if index == 0 else (f'{remote}/runs/{run}/wisig-score.log' if name == 'wisig' else f'{local.as_posix()}/local-watcher.log'),
                   command=f'python -u -m experiments.pamf_lora_main.{module} '+('worker' if index == 0 else 'dispatch')+f' {remote}/releases/{run}-release/runtime.json'+(f' {name}' if index == 0 else ''),
                   expected_artifacts=['complete.json'] if index == 0 else ['scores.json'])
        row['seeds'].update(model=2026112967, data=2026112969, augmentation=2026112968)
    (local/'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    shutil.copyfile(root/parent/'context.json', local/'context.json')
