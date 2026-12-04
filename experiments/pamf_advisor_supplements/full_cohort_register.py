"""Fill the project experiment registry template for the fixed evaluation."""
import argparse
import json
from pathlib import Path

from .full_cohort import RUN, SEEDS, VIEWS, READOUTS

PROJECT = '/home/szu2070436088/2510044040/CV-SincNet'
PYTHON = '/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python'
RELEASE = f'{PROJECT}/releases/{RUN}-release'
ROOT = f'{PROJECT}/runs/{RUN}'
CONTEXT = f'{PROJECT}/releases/20261027-phase1-pamf-paper-completion-m119-r03-release/context.json'
COMMAND = f'{PYTHON} -u -m experiments.pamf_advisor_supplements.full_cohort dispatch --config {RELEASE}/runtime.json'


def create(spec):
    spec.update(run_id=RUN, group_id='phase1-dura-paper-full-cohort',
        display_name='论文补充：DURA 粗估计与展开结构完整人群三种子对比',
        description='同一固定接收波形上比较原始识别、原 DURA 粗估计、单阶段展开、独立训练单次恢复和完整 DURA。',
        kind='comparison', tags=['PAMF', 'DURA', 'coarse', 'same-IQ', 'three-seed'],
        parent_run_ids=['20261027-phase1-pamf-paper-completion-m119-r03',
                        '20261124-phase1-pamf-dura-advisor-s2026092701-r01',
                        '20261021-phase1-T1-DURA-G-ablation-m21-r01'],
        authorization='2026-12-04 用户要求补充粘贴的论文建议并直接启动，多跑实验。')
    spec['code'].update(commit='Git HEAD at release; see remote runtime.json',
        checkout='Git branch codex/pamf-paper-full-cohort-20261204', environment=PYTHON, cwd=RELEASE)
    spec['data'].update(dataset='WiSig ManySig', version='20261023 Main split fixed received-IQ views',
        representation='FP32 2x256 normalized IQ', contract_ref=CONTEXT,
        physical_ids_ref=f'{PROJECT}/runs/20261023-phase1-practical-residual-full2x2-m600-r01/data/views/F0-cross_{{rx,both}}/index.npz',
        label_map_ref=CONTEXT, tx_sets_ref=CONTEXT, source_receivers=[1,3,4,6,8],
        target_receivers=[0,2,5,7,9,10,11], source_days=[1,2,3], target_days=[0,1,2,3],
        roles={'L_s':'4 source IQ samples for no-query smoke', 'U_s':'none at evaluation', 'V':'none at evaluation'},
        train_ratio='historical F0 L/U/V=6300/56700/27000', split_id='F0 Main split Phase1',
        validation_ref=CONTEXT, support_query_ref='Phase1 target frozen prediction; no support or adaptation',
        leo_config_ref='existing clean and six fixed practical residual views')
    spec['permissions'].update(regime='source_only', query_use='test_only',
        claim_scope='Phase1 WiSig terrestrial records with simulated practical impairments; exposed development benchmark')
    spec['checkpoint'].update(initialization='Frozen existing paper F; no training or parameter updates',
        sources=['PAMF final E50 shuffled three-view SSL seeds 2026092701/02/03, fixed source F0',
                 'DURA v1 R69 stage2 source F0 LU final E20/4940',
                 'G-ablation coarse_only F0 final E20/4940, independent single-pass network'],
        contract_check_ref=CONTEXT, provenance_verdict='Existing strict loaders verify F0 role contract, checkpoint identity, fixed epochs and source-only training',
        selection_rule='All three paper model seeds and predefined routes; fixed source-final, no target selection')
    spec['execution'].update(host='N607', launch_owner='codex-pamf-full-cohort-20261204',
        gpu_policy='At most one own worker per card and two total CUDA processes including other owners; >=9000 MiB free; up to three own workers and one CPU scorer',
        remote_run_root=ROOT, remote_log_root=f'{ROOT}/logs', local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=COMMAND, stop_rule='On a failed source smoke, protocol or runtime failure stop new dispatch; leave healthy own workers and all outputs intact')
    spec['expected_artifacts']=['smoke.json','pipeline_state.json','readouts/<seed>/predictions/complete.json',
        'readouts/<seed>/scores/scores.json','summary.csv','summary.json']
    spec['metrics_plan'].update(metric_names=['accuracy','macro_f1','repairs','damage','net_correct'],
        dimensions=['model seed','population','scene','route','receiver','date','transmitter'],
        prediction_ref=f'{ROOT}/readouts/<seed>/predictions', scorer_ref=f'{ROOT}/readouts/<seed>/scores')
    spec['rows'] = []
    for seed in SEEDS:
        spec['rows'].append(dict(row_id=f's{seed}', method='Frozen Tri-SIG-TIME SSL plus five fixed readouts',
            purpose='matched full-cohort restoration comparison', config_ref=f'{ROOT}/predict-{seed}.json',
            resolved_config_ref=f'{ROOT}/predict-{seed}.json',
            data_overrides={'tests':{'cross_rx':126000,'cross_both':42000},'views':list(VIEWS),'readouts':list(READOUTS)},
            seeds={'model':seed,'split':392005,'data':392005,'augmentation':None,'support':None,'evaluation':None},
            seed_notes='No training, augmentation, sample selection or support; reuse fixed IQ and inherited F model seed.',
            k=None, scenario='clean and six fixed practical views', optimizer='not applicable; frozen evaluation',
            lr='not applicable', epochs=0, fl_rounds=None, budget_ref='All physical records; seven views; three F seeds; one shared G',
            output_root=f'{ROOT}/readouts/{seed}', log_path=f'{ROOT}/logs/predict-{seed}.log',
            command=f'{PYTHON} -u -m experiments.pamf_advisor_supplements.full_cohort predict --config {ROOT}/predict-{seed}.json',
            expected_artifacts=['all seven frozen predictions for both populations','independent truth-last scores']))
    spec['notes']=['Raw and full DURA decisions reused from exact paper row after complete ID and route checks.',
        'All prediction output is fixed before the separate scorer reads target identities.',
        'Three F seeds share one DURA; they do not estimate independent restoration-training variability.',
        'The benchmark and earlier subsampled comparisons have been observed during development.']
    return spec


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--template', required=True); p.add_argument('--output', required=True)
    a=p.parse_args(); result=create(json.loads(Path(a.template).read_text(encoding='utf-8')))
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
