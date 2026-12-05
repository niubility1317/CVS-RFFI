"""Register the post-observation, three-seed held-out follow-up."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .heldout_star_b import RUN, MODULE, SEEDS, B_MATRIX, B_PILOT, ROUTES
from . import independent_receiver as held


def create(old, project, python):
    spec = deepcopy(old)
    root = f'{project}/runs/{RUN}'
    previous = f'{project}/runs/{held.RUN}'
    release = f'{project}/releases/{RUN}-release'
    spec.update(run_id=RUN, group_id='phase1-heldout-receiver-paper-comparison',
        display_name='RX 24-12：PAMF、STAR B 与固定 DURA 三识别器种子',
        description='固定三个识别器种子与一个 DURA，对同一 20216 条记录完成七景配对预测及独立评分。',
        parent_run_ids=[held.RUN, B_PILOT, B_MATRIX], replaces_run_id=None,
        authorization='2026-12-05 用户指定论文 STAR B、三识别器种子和单个固定 DURA，并允许使用空闲显卡。')
    spec['tags'] = ['PAMF', 'STAR B', 'DURA', 'heldout-receiver', 'three-model-seeds']
    spec['code'].update(commit='Git HEAD at release; see runtime.json', environment=python, cwd=release)
    spec['data'].update(physical_ids_ref=f'{previous}/data/truth/truth.npz',
        capsule_id=f'{held.RUN}-public', split_id=f'{held.RECEIVER}-D1-D3-fixed',
        roles={'L_s':'source-only no-query smoke', 'U_s':'unused', 'V':'unused',
               'target':f'{held.TOTAL} previously evaluated RX24-12 records, frozen evaluation only'})
    spec['permissions'].update(regime='source_only', query_use='test_only',
        claim_scope='Follow-up on same Full WiSig receiver after earlier single-seed results were observed; emission-event independence unknown')
    spec['checkpoint'].update(initialization='Frozen PAMF and STAR B from scratch checkpoints; identical fixed DURA v1.0 for all seeds',
        sources=['PAMF Main split E50 seeds 2026092701/02/03',
                 'STAR B cross-rx-label-anchor E100 seeds 2026092701/02/03',
                 'one fixed F0-LU DURA v1.0 R69 source-only checkpoint'],
        provenance_verdict='Each frozen checkpoint matches the F0 source contract; no new fitting or target-dependent checkpoint choice',
        selection_rule='Use all three preregistered seeds and fixed final checkpoints; reuse previous PAMF seed01 predictions')
    spec['execution'].update(host='N607', launch_owner='codex-heldout-star-b-20261205',
        gpu_policy='All GPUs eligible; at most one own worker per GPU, fewer than four total CUDA processes, >=10000 MiB free',
        remote_run_root=root, remote_log_root=f'{root}/logs', local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=f'{python} -u -m {MODULE} dispatch --config {release}/runtime.json',
        stop_rule='Stop on model/source mismatch, no-query smoke, prediction or independent scorer failure; preserve artifacts')
    spec['expected_artifacts']=['smoke-*.json', 'readouts/*/predictions/complete.json',
                                'readouts/*/scores/complete.json', 'summary.json', 'pipeline_state.json']
    spec['metrics_plan'].update(metric_names=['accuracy', 'macro_accuracy', 'macro_f1', 'repairs', 'damage'],
        dimensions=['model seed', 'system', 'scene', 'transmitter', 'date', 'transmitter-date'],
        prediction_ref=f'{root}/readouts', scorer_ref=f'{root}/summary.json')
    template = old['rows'][0]
    rows = []
    for seed in SEEDS:
        row = deepcopy(template)
        row.update(row_id=f'heldout-rx24-12-s{seed}', method='PAMF / STAR B / PAMF+DURA',
            purpose='fixed paired model-seed evaluation; same DURA checkpoint across seeds',
            config_ref=f'{root}/predict-{seed}.json', resolved_config_ref=f'{root}/predict-{seed}.json',
            data_overrides={'receiver':held.RECEIVER, 'classes':list(held.CLASSES), 'count':held.TOTAL,
                            'views':list(held.VIEWS), 'routes':list(ROUTES)},
            seeds=dict(template['seeds'], model=seed),
            seed_notes='Three F seeds, one fixed DURA checkpoint, fixed data and channel seeds.',
            output_root=f'{root}/readouts/{seed}/predictions', log_path=f'{root}/logs/predict-{seed}.log',
            command=f'{python} -u -m {MODULE} predict --config {root}/predict-{seed}.json')
        rows.append(row)
    spec['rows'] = rows
    spec['notes'] = [
        'This is a follow-up after the earlier PAMF/STAR A/DURA seed01 target scores were observed; no checkpoint is selected or trained from target results.',
        'Same validated RX24-12 public data, opaque IDs, physical records, channel seed, seven views and truth as the earlier run.',
        'Earlier seed01 PAMF and PAMF+DURA predictions are reused; STAR B and the other seeds obtain new frozen predictions.',
        'All three seeds and all routes must be complete before an independent scorer opens truth. Report the 21-record class and per-TX counts.',
        'All PAMF+DURA rows use the same F0-LU DURA v1.0 checkpoint; model-seed variation applies to the classifiers.',
    ]
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--project', required=True); parser.add_argument('--python', required=True)
    args = parser.parse_args()
    spec = create(json.loads(Path(args.template).read_text(encoding='utf-8')), args.project, args.python)
    Path(args.output).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
