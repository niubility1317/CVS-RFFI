import json
import shutil
from pathlib import Path

repo = Path('n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo')
run = '20261129-phase1-shared-scratch-relaxed-latency-s2026112967-r01'
parent = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
local = Path('project:/local_artifacts')/run
old = repo/'automation_reports/CV-SincNet/20261129-phase1-shared-jointfailure-latency-s2026112957-r01/experiment.json'
spec = json.loads(old.read_text(encoding='utf-8'))
spec.pop('registered_at', None)
remote = 'n607-project:'
spec.update(run_id=run, display_name='逐包松弛从头训练共同恢复单包时延',
            description='固定两侧从头训练权重后，在各自合法源 U 包上测量恢复器和默认头的单包推理成本。',
            parent_run_ids=[parent])
spec['code'].update(commit='b0682a07ba08dd105c868ae373c991a902cdf3bb', cwd=f'{remote}/releases/{run}-release')
spec['checkpoint'].update(initialization='Random-initialized dataset-specific scratch-relaxed restoration, fixed source-final step 10000',
                          sources=[parent], contract_check_ref='docs/goals/SHARED_SCRATCH_RELAXED_FORMAL_20261129.md',
                          selection_rule='fixed source-final step 10000')
command = (f'python -m experiments.pamf_lora_main.shared_scratch_relaxed_latency publish --repo {repo.as_posix()} '
           f'--output {local.as_posix()}/release --context {local.as_posix()}/context.json --ssh-config project:/tools/n607_ssh_config')
spec['execution'].update(gpu_policy='GPU 0 or 5, >=8192 MiB free, one sequential worker',
                         remote_run_root=f'{remote}/runs/{run}', remote_log_root=f'{remote}/runs/{run}',
                         local_artifact_root=local.as_posix(), launch_command=command,
                         stop_rule='Fail on invalid source checkpoint, nonfinite output, batch/individual disagreement or worker error; preserve other owners.')
row = spec['rows'][0]
row.update(row_id='scratch-relaxed-b1', method='scratch-relaxed DURA real-gain restoration and frozen default head',
           config_ref='experiments/pamf_lora_main/shared_scratch_relaxed_latency.py',
           resolved_config_ref=f'{remote}/releases/{run}-release/runtime.json',
           output_root=f'{remote}/runs/{run}', log_path=f'{remote}/runs/{run}/{{dataset}}.log', command=command)
spec['notes'] = ['Source U only; first two source packets for batch versus single-packet parity.',
                 '10 warmups and 100 synchronized B1 timings on one shared N607 GPU, includes input conversion and output transfer.',
                 'No target IQ or truth; no use in training or model selection.']
(local/'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
shutil.copyfile(local.parent/parent/'context.json', local/'context.json')
