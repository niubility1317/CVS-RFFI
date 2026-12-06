from pathlib import Path
import json

root=Path('project:')
previous='20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02'
run='20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03'
folder=root/'local_artifacts'/run
spec_path=folder/'experiment_spec.json'
old=(root/'automation_reports/CV-SincNet'/previous/'experiment.json').read_text(encoding='utf-8')
spec=json.loads(old.replace(previous,run))
spec.pop('registered_at',None)
spec.update(display_name='LoRa SDG 8192 点源域对比损失调节',
    description='保持 2×8192 IQ、batch 32、同源数据和普通 PL，基于源域梯度诊断调节 SDG 对比项权重与学习率。',
    tags=['lora','sdg','8192','balanced-contrast','semi-supervised','truth-last'],
    parent_run_ids=[previous,'20261205-phase1-lora-native-iq-pl-m5-r01'],
    authorization='2026-12-05 用户要求 SDG 全长输入并调整训练使源训练和验证正常；当前两组源域训练仍偏低，增加同种子权重调节候选，旧进程继续。')
spec['execution']['launch_owner']='Codex SDG balanced-contrast owner'
spec['execution']['gpu_policy']='One candidate worker on GPU 0/2/5/6 with >=6500 MiB free and a 16% CUDA allocator cap; other owners and prior candidates continue.'
spec['execution']['launch_command']=spec['execution']['launch_command'].replace('native_iq_sdg_b32_delivery','native_iq_sdg_balanced_delivery')
spec['metrics_plan']['scorer_ref']='experiments.pamf_lora_main.native_iq_sdg_balanced_delivery watch-score; truth after frozen prediction'
row=spec['rows'][0]
row.update(method='SDG on unit-RMS 2×8192 IQ; batch 32, source-diagnosed supervised/adversarial weights .1/10 and PL',
    config_ref='experiments/pamf_lora_main/native_iq_sdg_balanced.py',lr=.0003,
    command=row['command'].replace('native_iq_sdg_b32','native_iq_sdg_balanced'),
    budget_ref='200 epochs, L/U batch 32, Adam lr .0003; supervised contrast .1 and adversarial contrast 10; same two views, W24 source-L CE .5 and ordinary PL0.95 last 16 epochs.')
spec['notes']=['This is a modified SDG training recipe, not the untouched author configuration; original 1/100 and adjusted .1/10 versions are retained separately.',
    'Actual source-only initialization diagnostics: for batch 32, first-convolution gradient norms identity CE .00670, supervised contrast .0490 and weighted adversarial contrast .0284. A single batch does not prove sole causation.',
    'At source-only observation before this candidate, batch 4 was near random after 34 epochs and batch 32 fluctuated between approximately 10% and 21% validation by epoch 21; no target scores selected the changes.',
    'Training from scratch with seed 2026092702; W24 source-L augmentation and PL0.95 retained; fixed source validation selection, then independent truth-last clean evaluation.']
spec_path.write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(spec_path)
