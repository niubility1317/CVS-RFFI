"""Register fixed-restorer stress and channel classifier-seed completion."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .dura_three_seed import RUN, MODULE, CHANNEL_SEEDS, rows


def create(old, project, python):
    spec = deepcopy(old)
    root, release = f'{project}/runs/{RUN}', f'{project}/releases/{RUN}-release'
    spec.update(run_id=RUN, group_id='phase1-dura-stress-three-classifier-seeds',
        display_name='固定 DURA 的信道压力与重复信道：三识别器种子',
        description='复用第一种子结果，为原信道压力和四个重复信道补两个固定 PAMF 识别器种子。',
        parent_run_ids=['20261124-phase1-pamf-dura-advisor-s2026092701-r01',
                        '20261204-phase1-dura-channel-repeats-m2-r01',
                        '20261204-phase1-dura-channel-extra-m2-r01'], replaces_run_id=None,
        authorization='2026-12-05 用户要求 PAMF、DURA 相关对比补足三识别器种子，并固定同一个恢复器。')
    spec['tags'] = ['PAMF', 'DURA', 'fixed-restorer', 'three-model-seeds', 'channel-stress']
    spec['code'].update(commit='Git HEAD at release; see runtime.json', environment=python, cwd=release)
    spec['checkpoint'].update(initialization='Frozen PAMF E50 classifier seeds and one fixed DURA v1.0; no new training',
        sources=['original F0 PAMF E50 seeds 2026092701/02/03', 'one original F0-LU DURA v1.0 R69 checkpoint'],
        provenance_verdict='All checkpoints and the fixed DURA match the F0 source roles',
        selection_rule='Use all fixed classifier seeds, all preregistered channels and same sample IDs')
    spec['execution'].update(host='N607', launch_owner='codex-dura-stress-f3-20261205',
        gpu_policy='All eight GPUs eligible; one own worker per GPU, >=10000 MiB free, fewer than four total CUDA processes',
        remote_run_root=root, remote_log_root=f'{root}/logs', local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=f'{python} -u -m {MODULE} dispatch --config {release}/runtime.json',
        stop_rule='Stop dispatch on source-smoke, provenance, prediction or independent scoring failure; preserve partial outputs')
    spec['expected_artifacts']=['smoke.json', '*/predictions/complete.json', '*/scores/complete.json',
        'analysis/per_seed.csv', 'analysis/summary.csv', 'analysis/complete.json', 'pipeline_state.json']
    spec['metrics_plan'].update(dimensions=['classifier seed', 'channel seed', 'population', 'route', 'scenario', 'TX', 'RX'],
        prediction_ref=root, scorer_ref=f'{root}/analysis')
    template = old['rows'][0]; result = []
    for row in rows():
        item = deepcopy(template); key = row['key']; seed = row['model_seed']
        item.update(row_id=key, method='PAMF and PAMF+DURA; fixed v1.0',
            purpose='add one frozen classifier seed for the exact existing stress/channel condition',
            config_ref=f'{root}/configs/predict-{key}.json', resolved_config_ref=f'{root}/configs/predict-{key}.json',
            data_overrides=row, seeds=dict(template['seeds'], model=seed, evaluation=row.get('channel_seed', 20261124)),
            seed_notes='Only classifier seed varies; the same F0-LU DURA checkpoint is used for all rows.',
            scenario='17 original stress panels' if row['kind'] == 'stress' else 'clean and six fresh practical views',
            epochs=0, output_root=f'{root}/{key}/predictions', log_path=f'{root}/logs/predict-{key}.log',
            command=f'{python} -u -m {MODULE} predict --config {root}/configs/predict-{key}.json',
            expected_artifacts=['source-only no-query smoke', 'all fixed decisions', 'independent truth-last score'])
        result.append(item)
    spec['rows'] = result
    spec['notes'] = [
        'One fixed DURA v1.0 checkpoint for every classifier seed; no additional restorer is trained.',
        'Reuse existing seed01 scores; 10 new prediction rows cover two classifier seeds and original/four repeat channel conditions.',
        'Each population uses the original 3072 fixed physical IDs, with same scene/channel seed across classifier seeds.',
        'All requested predictions within each row are fixed before truth-last scoring; model selection never uses target scores.',
        'Repeat channel seeds: ' + ', '.join(map(str, CHANNEL_SEEDS)),
    ]
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--project', required=True); parser.add_argument('--python', required=True)
    args = parser.parse_args()
    spec = create(json.loads(Path(args.template).read_text(encoding='utf-8')), args.project, args.python)
    Path(args.output).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
