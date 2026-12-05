"""Register three-seed completion of distinct advisor adaptive profiles."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .adaptive_three_seed import RUN, MODULE, OLD_RUN, DEPENDENCY_RELEASE, rows, existing_rows
from .three_seed_matrix import RUN as BASE_RUN, VIEWS, CHANNEL_SEED


def create(old, project, python):
    spec = deepcopy(old)
    root, release = f'{project}/runs/{RUN}', f'{project}/releases/{RUN}-release'
    spec.update(run_id=RUN, group_id='phase1-adaptive-pamf-three-seed-completion',
        display_name='导师补实验：自适应 PAMF 三识别器种子补齐',
        description='九个独立自适应配方各补两个模型种子；十五个原版回退设置复用同期 PAMF 三种子。',
        parent_run_ids=[OLD_RUN, BASE_RUN], replaces_run_id=None,
        authorization='2026-12-05 用户要求 PAMF 相关实验补齐三识别器种子，恢复器固定同一版本。')
    spec['tags'] = ['PAMF', 'adaptive', 'three-model-seeds', 'advisor']
    spec['code'].update(commit='Git HEAD at release; see runtime.json', environment=python, cwd=release)
    spec['data'].update(contract_ref=f'{project}/runs/20261124-phase1-pamf-advisor-data-m32-r01/data/<setting>/source_contract.json',
        leo_config_ref='Original clean/six practical plus three fixed-seed LEO weak views', capsule_id=None, split_id=None)
    spec['checkpoint'].update(initialization='Same-setting, same-seed source-only E20 prefix from active fixed PAMF run; adaptive E21-E50 continuation',
        sources=[f'{BASE_RUN}: exact same-contract and same-seed E20 source prefix',
                 f'{OLD_RUN}: frozen original adaptive seed01 checkpoint and seven-view predictions',
                 f'{DEPENDENCY_RELEASE}: historical adaptive profile implementation'],
        provenance_verdict='E20 prefix must be scratch, same source contract and model seed, 4440 updates, no target or hidden-U truth',
        selection_rule='All fixed final E50 seeds; no target-dependent checkpoint selection')
    spec['execution'].update(host='N607', launch_owner='codex-adaptive-f3-20261205',
        gpu_policy='All GPUs eligible; at most one own worker per GPU, >=12000 MiB free, fewer than four total CUDA processes',
        remote_run_root=root, remote_log_root=f'{root}/logs', local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=f'{python} -u -m {MODULE} dispatch --config {release}/runtime.json',
        stop_rule='Wait for exact parent E20; stop new dispatch on training, prediction or scoring technical failure; preserve other owners')
    spec['expected_artifacts']=['smoke.json', 'F/*/source/complete.json', 'readouts/*/predictions/complete.json',
        'readouts/*/scores/complete.json', 'analysis/per_seed.csv', 'analysis/summary.csv', 'analysis/complete.json', 'pipeline_state.json']
    spec['metrics_plan'].update(metric_names=['accuracy','macro_f1'],
        dimensions=['setting','adaptive profile','model seed','population','scenario','TX','RX','date'],
        prediction_ref=f'{root}/readouts', scorer_ref=f'{root}/analysis')
    template = old['rows'][0]; result = []
    for row in rows():
        item = deepcopy(template); name, seed = row['row_id'], row['model_seed']
        item.update(row_id=name, method='Adaptive PAMF', purpose='continue exact same-seed E20 prefix to fixed E50',
            config_ref=f'{root}/configs/train__{name}.json', resolved_config_ref=f'{root}/F/{name}/source/resolved_config.json',
            data_overrides=dict(row, views=list(VIEWS)), seeds=dict(template['seeds'], model=seed, evaluation=CHANNEL_SEED),
            seed_notes='Same-seed source-only prefix and continuation; fixed channel seed.', scenario='clean, six practical, three LEO weak views',
            epochs=50, output_root=f'{root}/F/{name}/source', log_path=f'{root}/logs/train__{name}.log',
            command=f'{python} -u -m {MODULE} train --config {root}/configs/train__{name}.json',
            expected_artifacts=['matched E20 prefix', 'fixed E50 source checkpoint', 'truth-blind ten-view predictions', 'independent score'])
        result.append(item)
    for row in existing_rows():
        item = deepcopy(template); name = row['row_id']
        item.update(row_id=name, method='Adaptive PAMF', purpose='reuse original seven-view predictions and add three weak views',
            config_ref=f'{root}/configs/predict__{name}.json', resolved_config_ref=f'{root}/configs/predict__{name}.json',
            data_overrides=dict(row, views=list(VIEWS)), seeds=dict(template['seeds'], model=row['model_seed'], evaluation=CHANNEL_SEED),
            seed_notes='Original frozen adaptive seed01; fixed weak-channel seed.', scenario='clean, six practical, three LEO weak views',
            epochs=0, output_root=f'{root}/readouts/{name}/predictions', log_path=f'{root}/logs/predict__{name}.log',
            command=f'{python} -u -m {MODULE} predict --config {root}/configs/predict__{name}.json',
            expected_artifacts=['reused seven-view predictions', 'three weak-view predictions', 'independent score'])
        result.append(item)
    spec['rows'] = result
    spec['notes'] = [
        'Nine adaptive settings use a distinct profile or label anchor: 18 new same-seed E20-to-E50 continuations.',
        'Fifteen adaptive fallback settings are identical to the original PAMF recipe and reuse the three-seed results in ' + BASE_RUN + '.',
        'The 24 PL comparison settings reuse the three-seed rows in ' + BASE_RUN + '.',
        'Nine existing adaptive seed01 checkpoints reuse their seven frozen views and add three LEO weak views.',
        'No DURA checkpoint is trained or replaced; the same fixed DURA v1.0 remains the restoration version.',
    ]
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--project', required=True); parser.add_argument('--python', required=True)
    args = parser.parse_args()
    spec = create(json.loads(Path(args.template).read_text(encoding='utf-8')), args.project, args.python)
    Path(args.output).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
