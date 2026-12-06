from pathlib import Path
import json

root=Path('project:')
previous='20261205-phase1-lora-native-iq-pl-m5-r01'
run='20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04'
folder=root/'local_artifacts'/run
spec=json.loads((root/'automation_reports/CV-SincNet'/previous/'experiment.json').read_text(encoding='utf-8'))
project='n607-project:'
remote=project+'/runs/'+run
release=project+'/releases/'+run+'-release'
repo='n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010'
spec.pop('registered_at',None)
spec.update(run_id=run,group_id='phase1-lora-star-b-source-warmup',
    display_name='LoRa STAR B 教师预热与半监督 PL 调整',
    description='原生 2×256 IQ／FFT 输入和 STAR B 机制不变；固定教师时刻改为 E40，标签 CE 衰减结束改为 E55。',
    tags=['lora','star-b','teacher-warmup','semi-supervised','truth-last'],
    parent_run_ids=[previous,'20261127-phase1-star-b-practical-m57-r01'],
    authorization='2026-12-05 用户要求其他方法保留原输入并调整训练、继续使用半监督 PL；原 STAR B 前 51 轮 PL 接受为 0，补充同种子教师预热候选。')
spec['code']=dict(commit='实际发布 Git commit 见 release/submit.json',checkout=repo,
    environment='<host-home>/.conda/envs/CVS-RFFI/bin/python',cwd=release)
spec['data']['representation']='STAR B fourth-chirp center 1ms 2×256 IQ, native unit-RMS IQ/FFT 2×2048 packing; original physical L/U/V and target IDs.'
spec['permissions']['external_method_exception']='STAR B source-only frozen teacher, dual-confidence threshold .9, dual BN and E76–E100 EMA; teacher freeze delayed to epoch 40, CE ramp ends epoch 55.'
spec['checkpoint']['initialization']='STAR B from scratch; teacher snapshot derived only from the current row epoch 40.'
spec['checkpoint']['sources']=[]
spec['checkpoint']['provenance_verdict']='Scratch, no historical classifier weights used.'
spec['checkpoint']['selection_rule']='STAR B fixed E76–E100 EMA, source-L BN re-estimation and source-V teacher temperature calibration; full source L/V evaluation after freeze.'
spec['execution']=dict(host='N607',launch_owner='Codex STAR B warmup owner',
    gpu_policy='One candidate worker on GPU 2/5/6 with >=5000 MiB free and a 12.5% CUDA allocator cap; other owners and existing runs continue.',
    remote_run_root=remote,remote_log_root=remote+'/logs',local_artifact_root=str(folder).replace('\\','/'),
    launch_command='<host-home>/.conda/envs/ssr-gpu/python.exe -m experiments.pamf_lora_main.native_iq_star_warm_delivery publish --repo "'+repo+'" --output "'+str(folder/'release').replace('\\','/')+'" --context "project:/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "project:/tools/n607_ssh_config"',
    stop_rule='Stop this candidate only for source smoke, protocol, worker or frozen-prediction technical errors; preserve existing owners and prior STAR row.')
spec['expected_artifacts']=['actual-source L16/U32 GPU smoke with accepted-PL branch and checkpoint roundtrip',
    'F/star_b-2026092702/resolved_config.json, epochs.jsonl, stage1.pt and complete.json',
    'predictions/star_b-2026092702/complete.json with 15 receiver predictions',
    'independent truth-last score and summary']
spec['metrics_plan']['prediction_ref']=remote+'/predictions'
spec['metrics_plan']['scorer_ref']='experiments.pamf_lora_main.native_iq_star_warm_delivery watch-score; truth after frozen predictions'
row=next(r for r in spec['rows'] if r['row_id']=='star_b-2026092702')
row.update(method='STAR B native IQ/FFT with E40 teacher, E55 CE ramp and original dual-confidence PL',
    config_ref='experiments/pamf_lora_main/native_iq_star_warm.py',
    resolved_config_ref=remote+'/F/star_b-2026092702/resolved_config.json',
    budget_ref='100 epochs; L batch 16, U batch 32; teacher E40, CE ramp E40–E55, native dual-confidence PL threshold .9, E76–E100 EMA.',
    output_root=remote+'/F/star_b-2026092702',log_path=remote+'/logs/train-star_b-2026092702.log',
    command='<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.native_iq_star_warm train '+remote+'/configs/train-star_b-2026092702.json',
    expected_artifacts=[remote+'/F/star_b-2026092702/complete.json',remote+'/predictions/star_b-2026092702/complete.json',str(folder/'readout/scores-star_b-2026092702.json').replace('\\','/')])
spec['rows']=[row]
spec['notes']=['Existing STAR B baseline has zero accepted PL across first 51 epochs and 285600 U exposures; source V at teacher freeze was low.',
    'Warmup modification preserves B objectives, dual-confidence threshold, dual BN, W24 source L/U augmentation and EMA, but is an adapted schedule rather than the unmodified B recipe.',
    'One model seed 2026092702 and identical physical split; no target score used to select E40/E55. Both versions are preserved.',
    'Smoke forces threshold 0 only to test the all-accepted GPU branch. Training retains threshold .9 and must report actual accepted U count.']
(folder/'experiment_spec.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(folder/'experiment_spec.json')
