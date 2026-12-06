from pathlib import Path
import json

root = Path('project:')
run = '20261205-phase1-lora-native-iq-pl-m5-r01'
prior = '20261204-phase1-lora-cis-comparisons-pl-m18-r01'
folder = root/'local_artifacts'/run
spec_path = folder/'experiment_spec.json'
spec = json.loads(spec_path.read_text(encoding='utf-8'))
old = json.loads((root/'automation_reports/CV-SincNet'/prior/'experiment.json').read_text(encoding='utf-8'))
project = 'n607-project:'
remote = project+'/runs/'+run
release = project+'/releases/'+run+'-release'
repo = 'n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010'
spec.update(run_id=run, group_id='phase1-lora-native-iq-input-comparisons',
    display_name='LoRa 原生 IQ 单种子 PL 对比与 SDG 8192 点训练', kind='comparison', stage='Phase1',
    description='同一 LoRa 划分，SDG 接收完整 2×8192 IQ，RIEI、DRIFT-v2、IB-RFF 和 STAR B 使用原 2×256 IQ；用源端 L/V 调整训练并报告 PL。',
    tags=['lora','native-iq','sdg-8192','comparison','semi-supervised','truth-last'],
    comparison_group_id='lora_rx5_main_v1:392005',
    parent_run_ids=[prior,'20261122-phase1-lora-full-external-m12-r02','20261122-phase1-lora-external-source-opt-m4-r06'],
    authorization='2026-12-05 用户要求 SDG 输入 2×8192、其他方法沿用原输入并调整训练与验证；本对话延续 N607 直接启动、单模型种子及源端星地增强与 PL。')
spec['code'] = dict(commit='实际发布 Git commit 见 release/submit.json', checkout=repo,
    environment='<host-home>/.conda/envs/CVS-RFFI/bin/python', cwd=release)
spec['data'] = old['data']
spec['data'].update(representation='SDG unit-RMS full packet [2,8192]; RIEI/DRIFT/IB/STAR B fourth chirp center 1ms resampled to unit-RMS [2,256]; STAR B native [2,2048] time/FFT packing.',
    validation_ref='VALIDATED_ONCE 20261122-phase1-lora-full-aligned-data-r01-release; split lora_rx5_main_v1:392005',
    leo_config_ref='Exact prior W24 source-L two-draw native packet cache; STAR B additionally reuses prior source-U-only W24-family draw.')
spec['permissions'] = dict(regime='source_only', query_use='frozen_prediction_only',
    external_method_exception='STAR B retains its source-only teacher, dual-confidence PL and EMA; other methods use ordinary current-model PL.',
    claim_scope='Same established, previously exposed LoRa target benchmark; native-input adaptations with different visible waveform lengths; one seed.')
spec['checkpoint'] = dict(initialization='All official rows from scratch; IB-RFF stage 2 inherits only its own source-selected stage 1.', sources=[],
    contract_check_ref='Full packet source contract and physical LoRa split lora_rx5_main_v1:392005; no external trained checkpoint used for training.',
    provenance_verdict='Scratch training; prior source-only SDG checkpoint is used solely for local no-query interface smoke.',
    selection_rule='Each non-STAR stage uses the last 16 PL epochs: intermediate stage selects minimum NLL on the fixed stratified 500 source-V examples; final stage selects best source-V accuracy then lowest NLL. STAR B uses its fixed E76–E100 inference EMA and source-L BN re-estimation. Each selected model is then measured on full source L and V.')
spec['execution'] = dict(host='N607', launch_owner='Codex native LoRa IQ owner',
    gpu_policy='User authorized direct N607 start with existing compute jobs and requested parallel comparison work. At most one this-run worker per GPU; live free memory >=5000 MiB, SDG >=10000 MiB; torch allocator ceilings about 3 GiB (other methods) and 6 GiB (SDG). Existing owners are not changed.',
    remote_run_root=remote, remote_log_root=remote+'/logs', local_artifact_root=str(folder).replace('\\','/'),
    launch_command='<host-home>/.conda/envs/ssr-gpu/python.exe -m experiments.pamf_lora_main.native_iq_delivery publish --repo "'+repo+'" --output "'+str(folder/'release').replace('\\','/')+'" --context "project:/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "project:/tools/n607_ssh_config"',
    stop_rule='Stop for source smoke/protocol errors. Isolate failed rows; two source training failures with the same final error stop pending training, while healthy workers and fixed predictions remain intact.')
spec['expected_artifacts']=['smoke/complete.json with source L/U checkpoint round trips',
    'F/<method>-2026092702/resolved_config.json, epoch logs, stage checkpoints and complete.json',
    'predictions/<method>-2026092702/complete.json plus 15 frozen clean predictions',
    'independent per-row truth-last scores and summary']
spec['metrics_plan'] = dict(metric_names=['source L accuracy/NLL','source V accuracy/NLL','PL accepted/exposed','clean target accuracy','macro F1','per RX and TX accuracy','duration','peak GPU memory'],
    dimensions=['model seed','method','source role','target receiver','TX','clean'],
    prediction_ref=remote+'/predictions',
    scorer_ref='experiments.pamf_lora_main.native_iq_delivery watch-score; truth read only after each frozen row')
budgets = {'riei':(100,32,.0001,1),'drift':(100,32,.0001,1),'ibrff':(200,32,.001,2),
           'sdg':(200,4,.001,1),'star_b':(100,16,.001,1)}
names = {'riei':'RIEI with native 2×256 IQ and alternating objectives',
         'drift':'DRIFT-v2 native 2×256 IQ, dropout .2, Adam weight decay 1e-4 and 20–40 dB clean AWGN',
         'ibrff':'IB-RFF native 2×256 IQ, FAN dropout .1, two stages and HSIC',
         'sdg':'SDG original MACNN on full 2×8192 IQ, augmentation depths 1/0 and native contrast losses',
         'star_b':'WiSig STAR B native 2×256 IQ/FFT, dual BN and native semi-supervised objective'}
spec['rows'] = []
for method,(epochs,batch,lr,stages) in budgets.items():
    row = method+'-2026092702'
    spec['rows'].append(dict(row_id=row, method=names[method], purpose='single_seed_comparison',
        config_ref='experiments/pamf_lora_main/native_iq_train.py',
        resolved_config_ref=remote+'/F/'+row+'/resolved_config.json', data_overrides={},
        seeds=dict(model=2026092702,split=392005,data=392005,augmentation=2026112548,support=None,evaluation=392005),
        seed_notes='Model seed controls initialization and sampling; W24 L/U caches use their registered fixed source seeds; no support.',
        k=None, scenario='clean single-packet direct', optimizer='Adam'+(' with alternating encoders' if method=='riei' else ''),
        lr=lr, epochs=epochs, fl_rounds=None,
        budget_ref=f'{stages} stages × {epochs} epochs; L batch {batch}; source L and V 500 stratified samples/epoch and full L/V after freeze. '+
            ('STAR B retains its teacher, dual-confidence PL and fixed EMA.' if method=='star_b' else 'PL threshold .95, weight 1, final 16 epochs/stage; W24 source-L satellite CE .5.'),
        output_root=remote+'/F/'+row, log_path=remote+'/logs/train-'+row+'.log',
        command='<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.native_iq_run train '+remote+'/configs/train-'+row+'.json',
        expected_artifacts=[remote+'/F/'+row+'/complete.json',remote+'/predictions/'+row+'/complete.json',str(folder/'readout'/('scores-'+row+'.json')).replace('\\','/')]))
spec['notes']=['SDG full-length source training is from scratch; 2×8192 is the whole captured preamble at native 1 MHz.',
    'RIEI and DRIFT are LoRa transfer implementations; adjustments, including DRIFT regularization, are reported and not claimed as untouched author originals.',
    'Source V is an already-exposed source split; all target outcomes were already exposed in preceding LoRa studies. No target score is used to tune this matrix.',
    'RIEI/DRIFT/IB/SDG use PL .95 for final 16 epochs per stage; STAR B retains its existing teacher-based PL, not ordinary PL.',
    'Source-only prior diagnostics: RIEI overfit gap ~20pp, DRIFT 98.75%/38.68%, IB-RFF 49.18%/45.53%, SDG 59.79%/53.44%; historical settings differ from this run.']
spec_path.write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(spec_path)
