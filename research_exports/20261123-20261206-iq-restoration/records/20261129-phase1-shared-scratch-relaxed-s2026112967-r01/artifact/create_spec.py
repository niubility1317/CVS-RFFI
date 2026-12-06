import json
import shutil
from pathlib import Path

repo = Path('n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo')
old = '20261129-phase1-shared-scratch-dura-realgain-s2026112963-r01'
run = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
local_root = Path('project:/local_artifacts')
local = local_root/run
spec = json.loads((local_root/old/'spec.json').read_text(encoding='utf-8'))
remote = 'n607-project:'
spec.update(run_id=run, display_name='逐包松弛实增益双数据集从头训练',
            description='在共同 DURA 实增益恢复后加入逐包松弛物理求解，两数据集分别随机初始化训练。',
            parent_run_ids=[])
spec['code'].update(commit='9f58bb26e31124ade69b5bfdddfe859a5c7c5c2f', cwd=f'{remote}/releases/{run}-release')
spec['checkpoint']['initialization'] = 'Random hidden layers, zero identity output heads, three copied random priors; no restoration checkpoint.'
spec['execution'].update(gpu_policy='N607 GPU 0/5, each >=8192 MiB free, one run worker per GPU',
                         remote_run_root=f'{remote}/runs/{run}', remote_log_root=f'{remote}/runs/{run}',
                         local_artifact_root=local.as_posix(),
                         launch_command=f'python -m experiments.pamf_lora_main.shared_scratch_relaxed_train publish --repo {repo.as_posix()} --output {local.as_posix()}/release --context {local.as_posix()}/context.json --ssh-config project:/tools/n607_ssh_config')
for row in spec['rows']:
    name = row['row_id']
    row.update(method='Random-initialized shared packet-relaxed DURA real-gain restoration',
               config_ref='experiments/pamf_lora_main/shared_scratch_relaxed_train.py',
               resolved_config_ref=f'{remote}/releases/{run}-release/runtime.json',
               seed_notes='Model seed 2026112967; data selection seed +2; simulation seed +1; source split 392005.',
               output_root=f'{remote}/runs/{run}/{name}', log_path=f'{remote}/runs/{run}/{name}-worker.log',
               command=f'python -u -m experiments.pamf_lora_main.shared_scratch_relaxed_train worker {remote}/releases/{run}-release/runtime.json {name}')
    row['seeds'].update(model=2026112967, data=2026112969, augmentation=2026112968)
spec['notes'] = ['Both datasets retrain all restoration parameters from random initialization; frozen dataset teachers authorized.',
                 'Based on earlier packet-relaxed fusion showing small positive paired target pilot changes on both datasets; confidence intervals overlap zero.',
                 'Earlier pilot used initialized experts; this scratch adaptation is a new model and has no inherited accuracy result.',
                 'Full seven-view formal test preregistered in docs/goals/SHARED_SCRATCH_RELAXED_FORMAL_20261129.md.']
(local/'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
shutil.copyfile(local_root/old/'context.json', local/'context.json')
