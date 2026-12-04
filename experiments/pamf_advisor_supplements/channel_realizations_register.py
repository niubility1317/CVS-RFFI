"""Register two fixed fresh-channel realizations over identical packet IDs."""
import argparse
import json
from pathlib import Path

from .channel_realizations import RUN,SEEDS,PANELS,ROUTES,COUNT,PANEL_SEED

PROJECT='/home/szu2070436088/2510044040/CV-SincNet'
PYTHON='/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python'
ROOT=f'{PROJECT}/runs/{RUN}';RELEASE=f'{PROJECT}/releases/{RUN}-release'
CONTEXT=f'{PROJECT}/releases/20261027-phase1-pamf-paper-completion-m119-r03-release/context.json'
COMMAND=f'{PYTHON} -u -m experiments.pamf_advisor_supplements.channel_realizations dispatch --config {RELEASE}/runtime.json'


def create(spec):
    spec.update(run_id=RUN,group_id='phase1-dura-channel-realization-variance',
        display_name='论文补充：固定物理样本的两组新星地信道实现',
        description='同一批物理记录与冻结PAMF/DURA，重复生成两组独立种子星地信道并逐包配对直接识别与恢复。',
        kind='comparison',tags=['DURA','PAMF','fresh-channel','same-packet'],
        parent_run_ids=['20261124-phase1-pamf-dura-advisor-s2026092701-r01'],
        authorization='2026-12-04 用户要求补充所附论文实验并启动，包括改变信道随机实现。')
    spec['code'].update(commit='Git HEAD at release; see remote runtime.json',checkout='Git branch codex/pamf-paper-full-cohort-20261204',environment=PYTHON,cwd=RELEASE)
    spec['data'].update(dataset='WiSig ManySig',version='Main split frozen physical sample, two new practical random realizations',
        representation='FP32 unit-RMS 2x256 IQ',contract_ref=CONTEXT,
        physical_ids_ref=f'{PROJECT}/runs/20261124-phase1-pamf-dura-advisor-s2026092701-r01/predictions/{{cross_rx,cross_both}}.npz',
        label_map_ref=CONTEXT,tx_sets_ref=CONTEXT,source_receivers=[1,3,4,6,8],target_receivers=[0,2,5,7,9,10,11],
        source_days=[1,2,3],target_days=[0,1,2,3],roles={'L_s':'4 source packets for no-query smoke','U_s':'unused','V':'unused'},
        train_ratio='historical F0 model; no new training',split_id='F0 Main split Phase1',validation_ref=CONTEXT,
        support_query_ref='frozen target prediction; no support or adaptation',leo_config_ref='six practical residual scenarios; one fixed simulated receiver profile per channel seed')
    spec['permissions'].update(regime='source_only',query_use='test_only',claim_scope='previously exposed WiSig physical records and simulated channel, not independent receiver data')
    spec['checkpoint'].update(initialization='Frozen paper PAMF seed 2026092701 and original F0 DURA-LU',
        sources=['20261027-phase1-pamf-repl-shuffled-views-m16-r02 F seed2026092701','F0 original DURA v1 R69'],
        contract_check_ref=CONTEXT,provenance_verdict='Existing strict loaders verify source roles and checkpoint identity',selection_rule='Fixed final checkpoints and all predefined channel seeds; no target feedback')
    spec['execution'].update(host='N607',launch_owner='codex-dura-channel-repeats-20261204',
        gpu_policy='One own worker/card, two total CUDA processes including other owners, >=9000 MiB free; one CPU scorer',
        remote_run_root=ROOT,remote_log_root=f'{ROOT}/logs',local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=COMMAND,stop_rule='Stop new dispatch on failed source smoke, target-ID mismatch, invalid values or scorer failure; preserve running work')
    spec['expected_artifacts']=['smoke.json','pipeline_state.json','<channel_seed>/predictions/complete.json',
        '<channel_seed>/scores/scores.csv','summary.csv','summary.json']
    spec['metrics_plan'].update(metric_names=['accuracy','macro_f1','repairs','damage','net_correct'],
        dimensions=['channel seed','receiver','transmitter','scene','population','route'],
        prediction_ref=f'{ROOT}/<channel_seed>/predictions',scorer_ref=f'{ROOT}/<channel_seed>/scores')
    spec['rows']=[]
    for seed in SEEDS:
        out=f'{ROOT}/{seed}'
        spec['rows'].append(dict(row_id=f'channel-s{seed}',method='Frozen PAMF and DURA on fresh practical channel',purpose='paired channel-realization variation',
            config_ref=f'{ROOT}/predict-{seed}.json',resolved_config_ref=f'{ROOT}/predict-{seed}.json',
            data_overrides={'physical_samples_per_population':COUNT,'population_selection_seed':PANEL_SEED,'panels':list(PANELS),'routes':list(ROUTES)},
            seeds={'model':2026092701,'split':392005,'data':PANEL_SEED,'augmentation':seed,'support':None,'evaluation':seed},
            seed_notes='Same physical ID sample in every seed; augmentation/evaluation seed changes received channel and synthetic receiver profile. No support.',
            k=None,scenario='clean plus six freshly generated practical residual scenes',optimizer='not applicable; frozen evaluation',lr='not applicable',
            epochs=0,fl_rounds=None,budget_ref='3072 fixed packets per target population, six channel scenes and clean',output_root=out,
            log_path=f'{ROOT}/logs/predict-{seed}.log',command=f'{PYTHON} -u -m experiments.pamf_advisor_supplements.channel_realizations predict --config {ROOT}/predict-{seed}.json',
            expected_artifacts=['both population frozen predictions','independent truth-last scores']))
    spec['notes']=['Each channel seed changes the simulated receiver profile and per-packet channel draws together.',
        'Identical physical sample IDs are reused across both seeds and the prior 20261124 stress experiment; these are not independent physical recordings.',
        'The one frozen F and one frozen G do not estimate model-training variation; report F/G replication separately.',
        'Clean IQ is used to simulate received channels; predictor only passes current received or restored IQ to frozen F.']
    return spec


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--template',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();spec=create(json.loads(Path(a.template).read_text(encoding='utf-8')))
    Path(a.output).write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
