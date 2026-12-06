from pathlib import Path
import json

root=Path('project:')
prior='20261205-phase1-lora-native-iq-pl-m5-r01'
run='20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02'
folder=root/'local_artifacts'/run
spec=json.loads((root/'automation_reports/CV-SincNet'/prior/'experiment.json').read_text(encoding='utf-8'))
project='n607-project:'
remote=project+'/runs/'+run
release=project+'/releases/'+run+'-release'
repo='n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010'
spec.update(run_id=run,group_id='phase1-lora-sdg-8192-training-adjustment',
    display_name='LoRa SDG 8192 点作者批次 32 源域训练调整',
    description='保留当前 SDG 2×8192 原始 IQ、源端增强、PL、种子和源域预算，将批次从 4 调整为作者设置的 32，检查源 L/V 收敛。',
    tags=['lora','sdg','8192','batch32','semi-supervised','truth-last'],
    parent_run_ids=[prior],authorization='2026-12-05 用户要求 SDG 全长输入并调整训练，使源训练和验证正常；当前批次 4 早期接近随机，增加同种子 batch 32 验证，不停止原训练。')
spec.pop('registered_at',None)
spec['code']=dict(commit='实际发布 Git commit 见 release/submit.json',checkout=repo,
    environment='<host-home>/.conda/envs/CVS-RFFI/bin/python',cwd=release)
spec['data']['representation']='SDG full native packet unit-RMS I/Q [2,8192], 1 MHz; same physical L/U/V and target IDs as parent.'
spec['permissions']['external_method_exception']='Ordinary current-model source-U PL, threshold .95 weight 1, final 16 epochs.'
spec['checkpoint']['initialization']='Scratch, no parent classifier state loaded.'
spec['checkpoint']['sources']=[]
spec['checkpoint']['provenance_verdict']='Scratch; same previously validated LoRa physical split as parent.'
spec['checkpoint']['selection_rule']='Among the last 16 source-PL epochs choose best accuracy on fixed stratified 500 source-V packets, then minimum NLL; evaluate all source L and V after freezing.'
spec['execution']=dict(host='N607',launch_owner='Codex SDG batch-32 owner',
    gpu_policy='One candidate worker on N607 GPU 5/6/7, live free memory >=8500 MiB; CUDA allocator capped to 25% of total GPU memory. Existing owners and the original batch-4 row continue.',
    remote_run_root=remote,remote_log_root=remote+'/logs',local_artifact_root=str(folder).replace('\\','/'),
    launch_command='<host-home>/.conda/envs/ssr-gpu/python.exe -m experiments.pamf_lora_main.native_iq_sdg_b32_delivery publish --repo "'+repo+'" --output "'+str(folder/'release').replace('\\','/')+'" --context "project:/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "project:/tools/n607_ssh_config"',
    stop_rule='Stop this candidate only for failed source smoke, invalid protocol, source worker failure or invalid frozen prediction. Keep all original run workers and partial artifacts.')
spec['expected_artifacts']=['32-packet actual-source GPU smoke with accepted-PL branch and checkpoint roundtrip',
    'F/sdg-2026092702/resolved_config.json, epochs-stage1.jsonl, stage1.pt and complete.json',
    'predictions/sdg-2026092702/complete.json with 15 receiver predictions',
    'independent truth-last score and summary']
spec['metrics_plan']['prediction_ref']=remote+'/predictions'
spec['metrics_plan']['scorer_ref']='experiments.pamf_lora_main.native_iq_sdg_b32_delivery watch-score; truth only after prediction freeze'
row=next(r for r in spec['rows'] if r['row_id']=='sdg-2026092702')
row.update(method='SDG author MACNN on 2×8192 IQ; source L batch 32, native depth 1/0 contrast and ordinary PL',
    config_ref='experiments/pamf_lora_main/native_iq_sdg_b32.py',
    resolved_config_ref=remote+'/F/sdg-2026092702/resolved_config.json',
    budget_ref='200 epochs; labeled and U batch 32, ordinary PL0.95 final 16 epochs; same optimizer, objectives and W24 source-L augmentation as batch-4 parent.',
    output_root=remote+'/F/sdg-2026092702',log_path=remote+'/logs/train-sdg-2026092702.log',
    command='<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.native_iq_sdg_b32 train '+remote+'/configs/train-sdg-2026092702.json',
    expected_artifacts=[remote+'/F/sdg-2026092702/complete.json',remote+'/predictions/sdg-2026092702/complete.json',str(folder/'readout/scores-sdg-2026092702.json').replace('\\','/')])
spec['rows']=[row]
spec['notes']=['One same-seed candidate; the active original SDG batch-4 row is preserved and continues independently.',
    'Batch size changes optimizer-step count per epoch and contrast sample composition, so this is a whole-training comparison, not an isolated memory change.',
    'On one real balanced 4-sample source batch at initialization, weighted adversarial contrast first-convolution gradient norm 1.0343 versus identity CE 0.01789. This is a limited diagnostic, not proof of the sole cause.',
    'Local actual-source GPU smoke forced all 32 U pseudo-labels to be accepted only for worst-case memory testing; training keeps the registered threshold 0.95.']
path=folder/'experiment_spec.json'
path.write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(path)
