"""Register the frozen held-out receiver comparison."""
import argparse
import json
from pathlib import Path

from .independent_receiver import RUN, MODULE, CLASSES, RECEIVER, TOTAL, VIEWS, ROUTES, SEED, DATA_SEED, CHANNEL_SEED

def create(spec, project, python, workspace):
    release = f'{project}/releases/{RUN}-release'
    root = f'{project}/runs/{RUN}'
    context = f'{project}/releases/20261027-phase1-pamf-paper-completion-m119-r03-release/context.json'
    command = f'{python} -u -m {MODULE} dispatch --config {release}/runtime.json'
    spec.update(run_id=RUN, group_id='phase1-heldout-receiver-paper-comparison',
        display_name='未参与主要历史划分的 RX 24-12：PAMF、STAR 和 DURA 配对测试',
        description='固定三种系统，对 Full WiSig eq 同一未见接收机的全部六类记录进行七景配对冻结预测及独立评分。',
        kind='comparison', tags=['PAMF', 'STAR', 'DURA', 'heldout-receiver', 'Full-WiSig'],
        parent_run_ids=['20261027-phase1-pamf-repl-shuffled-views-m16-r02',
                        '20261125-phase1-star-pamf-main-practical-m3-r01'],
        replaces_run_id='20261205-phase1-pamf-star-heldrx24-12-s2026092701-r01',
        authorization='2026-12-05 用户要求核实独立接收机或新会话并直接启动三种系统比较。')
    spec['code'].update(commit='Git HEAD at release; see runtime.json',
        checkout='codex/pamf-paper-full-cohort-20261204', environment=python, cwd=release)
    spec['data'].update(dataset='Full WiSig eq', version='20261029 validated 20 ZIP original release',
        representation='equalized 256-point FP32 I/Q, one unit-RMS normalization',
        contract_ref=f'{workspace}/docs/PAMF_PHASE2_FULL_EQ_VALIDATION_20261029.md',
        physical_ids_ref=f'{root}/data/truth/truth.npz', label_map_ref=context,
        tx_sets_ref='six registered Main split classes: ' + ', '.join(CLASSES),
        source_receivers=['1-19', '18-2', '19-2', '2-19', '3-19'], target_receivers=[RECEIVER],
        source_days=['2021_03_08', '2021_03_15', '2021_03_23'],
        target_days=['2021_03_08', '2021_03_15', '2021_03_23'],
        roles={'L_s': 'four source IQ packets for no-query smoke', 'U_s': 'unused', 'V': 'unused',
               'target': f'{TOTAL} RX24-12 six-class received records, frozen evaluation only'},
        train_ratio='reused original F0 training, no new fitting',
        capsule_id=f'{RUN}-public', split_id=f'{RECEIVER}-D1-D3-fixed',
        validation_ref=f'{workspace}/local_artifacts/pamf_phase2_full_eq_validation_20261029_r02/summary.json',
        support_query_ref='Phase1 frozen test only; no support or adaptation',
        leo_config_ref='clean and six practical residual scenarios, fixed random seed, identical paired inputs')
    spec['permissions'].update(regime='source_only', query_use='test_only',
        claim_scope='previously undocumented held-out receiver in the same Full WiSig collection; emission-event independence unknown')
    spec['checkpoint'].update(initialization='Frozen PAMF E50, original STAR E100 EMA and DURA v1.0; no new training',
        sources=['PAMF Main split F0 seed 2026092701, original final E50',
                 'Smooth STAR E A bn_budget Main split seed 2026092701, final E100 source BN',
                 'DURA F0-LU R69 v1.0, source-only L/U'],
        contract_check_ref=context,
        provenance_verdict='All three frozen models use the established F0 source contract; target receiver is outside the four inventoried compact RX sets',
        selection_rule='Use the preregistered seed and fixed final checkpoints; no target-based selection or repeat')
    spec['execution'].update(host='N607', launch_owner='codex-heldout-rx24-12-20261205',
        gpu_policy='GPU 1 only; at most one own worker and four total CUDA processes including other owners; >=10000 MiB free; one CPU scorer',
        remote_run_root=root, remote_log_root=f'{root}/logs', local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=command, stop_rule='Stop on source smoke, input contract, nonfinite IQ, prediction or independent scorer failure; preserve partial data')
    spec['expected_artifacts']=['smoke.json', 'data/complete.json', 'predictions/complete.json',
                                'scores/complete.json', 'scores/scores.csv', 'pipeline_state.json']
    spec['metrics_plan'].update(metric_names=['accuracy', 'macro_accuracy', 'macro_f1', 'repairs', 'damage'],
        dimensions=['system', 'scene', 'transmitter', 'date', 'transmitter-date'],
        prediction_ref=f'{root}/predictions', scorer_ref=f'{root}/scores')
    spec['rows']=[dict(row_id='heldout-rx24-12-s2026092701', method='PAMF / STAR / PAMF+DURA',
        purpose='paired frozen evaluation on a previously unreported target receiver',
        config_ref=f'{root}/predict.json', resolved_config_ref=f'{root}/predict.json',
        data_overrides={'receiver':RECEIVER, 'classes':list(CLASSES), 'count':TOTAL,
                        'views':list(VIEWS), 'routes':list(ROUTES)},
        seeds={'model':SEED, 'split':392005, 'data':DATA_SEED, 'augmentation':CHANNEL_SEED,
               'support':None, 'evaluation':CHANNEL_SEED},
        seed_notes='One fixed model seed and all available old-class packets; data seed shuffles order, channel seed fixes per-packet impairment.',
        k=None, scenario='clean plus six practical residual views', optimizer='not applicable; frozen evaluation',
        lr='not applicable', epochs=0, fl_rounds=None, budget_ref=f'{TOTAL} physical received records x seven views x three systems',
        output_root=f'{root}/predictions', log_path=f'{root}/logs/predict.log',
        command=f'{python} -u -m {MODULE} predict --config {root}/predict.json',
        expected_artifacts=['all route/view frozen predictions', 'independent truth-last score by TX and date'])]
    spec['notes']=[
        'RX24-12 is absent from the four inventoried compact receiver sets; registry search and tracked project search found no prior RX24-12 performance.',
        'Historical use outside the available project records and independence of underlying over-the-air emission events remain unverified.',
        'All available records are used; old class 14-10 has only 21 packets across three days, so macro-per-TX accuracy is primary and per-class counts are required.',
        'Full PKL is read per receiver/date; only the six registered TX arrays are extracted. Public prediction data is shuffled and has opaque IDs; truth stays in the independent score input.',
        'The three systems receive the identical generated practical IQ per physical record; no target label or target result is used to update, select or retry a model.',
        'The first run remained before source smoke and target access; this replacement changes only the preregistered resource policy.',
    ]
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--template', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--project', required=True); parser.add_argument('--python', required=True)
    parser.add_argument('--workspace', required=True)
    args = parser.parse_args()
    template = json.loads(Path(args.template).read_text(encoding='utf-8'))
    Path(args.output).write_text(json.dumps(create(template, args.project, args.python, args.workspace), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
