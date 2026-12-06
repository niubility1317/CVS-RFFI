import json
from pathlib import Path

repo = Path('n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo')
run = '20261129-phase1-shared-scratch-dura-realgain-s2026112963-r01'
local = Path('project:/local_artifacts') / run
previous = repo / 'automation_reports/CV-SincNet/20261129-phase1-shared-jointfailure-gain-s2026112957-r01/experiment.json'
spec = json.loads(previous.read_text(encoding='utf-8'))
remote = 'n607-project:'
spec.update(run_id=run, display_name='双数据集从头训练 DURA 实增益共同恢复',
            description='随机初始化共同恢复器，授权源域教师指导，固定末步后执行七景正式测试。',
            parent_run_ids=[], registered_at=None)
spec['code'].update(commit='534fc60206014213a4a9d123fa61894a86710cb6', cwd=f'{remote}/releases/{run}-release')
spec['data'].update(representation='LoRa 8192 and WiSig 256 complex IQ; identical source-trained restorer architecture',
                    views=['source U online simulated clean and received'],
                    roles={'train': 'source U only', 'validation': 'none; fixed terminal checkpoint'},
                    exposure='Prior target development and historical formal results exposed; current prior formal truth not yet read.')
spec['permissions']['claim_scope'] = 'User-authorized frozen source teachers and simulated source U pairs; no U TX truth, V, or target for training or selection.'
spec['checkpoint'] = {'initialization': 'Random hidden layers, zero identity output heads, three priors copied from the same initial random prior; no restoration checkpoint',
                      'sources': [{'ref': 'LoRa W24 E104', 'role': 'frozen source teacher'},
                                  {'ref': 'WiSig Tri-SIG-TIME SSL F0 default head', 'role': 'frozen source teacher'}],
                      'selection_rule': 'Fixed terminal step 10000, no source V or target selection.'}
spec['execution'].update(gpu_policy='N607 GPU 3/7, each at least 8192 MiB free, one run worker per GPU',
                         remote_run_root=f'{remote}/runs/{run}', remote_log_root=f'{remote}/runs/{run}',
                         local_artifact_root=str(local).replace('\\', '/'),
                         launch_command=f'python -m experiments.pamf_lora_main.shared_scratch_train publish --repo {repo.as_posix()} --output {local.as_posix()}/release --context {local.as_posix()}/context.json --ssh-config project:/tools/n607_ssh_config')
spec['expected_artifacts'] = ['lora/model.pt', 'wisig/model.pt', 'lora/fit.json', 'wisig/fit.json', 'state.json']
for row in spec['rows']:
    name = row['row_id']
    row.update(method='Shared randomly initialized DURA real-frequency gain',
               config_ref='experiments/pamf_lora_main/shared_scratch_train.py',
               resolved_config_ref=f'{remote}/releases/{run}-release/runtime.json',
               seed_notes='Model seed 2026112963; data choice seed +2; augmentation seed +1; fixed source split 392005.',
               scenario=['online source U identity, random FIR, phase and noise'],
               optimizer='AdamW lr 0.0003, weight decay 0.0001, cosine ending 0.00003',
               budget_ref=f'10000 updates, batch {2 if name == "lora" else 16}; fixed final checkpoint',
               output_root=f'{remote}/runs/{run}/{name}', log_path=f'{remote}/runs/{run}/{name}-worker.log',
               command=f'python -u -m experiments.pamf_lora_main.shared_scratch_train worker {remote}/releases/{run}-release/runtime.json {name}',
               expected_artifacts=['model.pt', 'fit.json'])
    row['seeds'].update(model=2026112963, data=2026112965, augmentation=2026112964, support=None, evaluation=None)
spec['notes'] = ['Common scratch model and training rule; independently trained dataset weights.',
                 'Identity output heads zero-initialized; three prior modules share copied random initial values.',
                 'Complete formal seven-view test registered in docs/goals/SHARED_SCRATCH_FORMAL_20261129.md; no source or target metric based selection.',
                 'Training diagnostics do not establish target recognition performance.']
spec.pop('registered_at', None)
(local/'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
