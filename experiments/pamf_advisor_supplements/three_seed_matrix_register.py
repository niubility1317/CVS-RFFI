"""Register the three-seed completion of the advisor data controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .three_seed_matrix import RUN, MODULE, OLD_ADVISOR, OLD_B, VIEWS, CHANNEL_SEED, rows, existing_rows


def create(old, project, python):
    spec = deepcopy(old)
    root, release = f'{project}/runs/{RUN}', f'{project}/releases/{RUN}-release'
    spec.update(run_id=RUN, group_id='phase1-advisor-three-seed-completion',
        display_name='导师补实验：PAMF、普通 PL 和 STAR B 三种子补齐',
        description='24 个固定标签预算、接收机组合和日期设置，各补两个识别器种子，复用既有首种子。',
        parent_run_ids=[OLD_ADVISOR, OLD_B, '20261124-phase1-pamf-advisor-adaptive-m48-r01'],
        replaces_run_id=None, authorization='2026-12-05 用户要求 STAR B 和 PAMF 相关设置补齐三种子。')
    spec['tags'] = ['PAMF', 'PL', 'STAR B', 'three-model-seeds', 'advisor']
    spec['code'].update(commit='Git HEAD at release; see runtime.json', environment=python, cwd=release)
    spec['data'].update(roles={'L_s':'per-setting fixed labeled source', 'U_s':'per-setting fixed unlabeled source; TX hidden',
        'V':'per-setting fixed labeled source validation', 'target':'per-setting locked cross-RX/cross-both test views'},
        contract_ref=f'{project}/runs/{OLD_ADVISOR}/data/<setting>/source_contract.json',
        physical_ids_ref=f'{project}/runs/{OLD_ADVISOR}/data/<setting>/source_contract.json and original prediction handles',
        leo_config_ref='Original six practical views plus fixed-seed leo_clear_weak, leo_low_elev_weak, leo_rain_weak',
        capsule_id=None, split_id=None)
    spec['permissions'].update(regime='source_only', query_use='test_only',
        claim_scope='Phase1 six-class frozen cross-receiver and date-specific comparisons on existing WiSig roles')
    spec['checkpoint'].update(initialization='New classifiers from scratch; no target, teacher checkpoint or cross-contract initialization',
        sources=['PAMF Tri-SIG-TIME SSL and ordinary PL original source recipes',
                 'STAR B original cross-rx-label-anchor source recipe',
                 'existing seed01 frozen predictions and independent scores'],
        provenance_verdict='Original validated per-setting L/U/V IDs and source-only paired IQ retained',
        selection_rule='Fixed final epoch, all three seeds, no target-dependent selection')
    spec['execution'].update(host='N607', launch_owner='codex-advisor-m144-20261205',
        gpu_policy='All eight GPUs eligible; at most one worker per GPU for this run, >=12000 MiB free and fewer than four total CUDA processes',
        remote_run_root=root, remote_log_root=f'{root}/logs', local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=f'{python} -u -m {MODULE} dispatch --config {release}/runtime.json',
        stop_rule='Stop dispatch after a source contract, no-query smoke, training, prediction, or independent score technical failure; preserve other owners and completed artifacts')
    spec['expected_artifacts']=['smoke.json', 'F/*/source/complete.json', 'readouts/*/predictions/complete.json',
        'readouts/*/scores/complete.json', 'analysis/per_seed.csv', 'analysis/summary.csv', 'analysis/complete.json', 'pipeline_state.json']
    spec['metrics_plan'].update(metric_names=['accuracy', 'macro_f1'],
        dimensions=['setting', 'method', 'model_seed', 'cross_rx/cross_both', 'scenario', 'transmitter', 'receiver', 'date'],
        prediction_ref=f'{root}/readouts', scorer_ref=f'{root}/analysis')
    template = old['rows'][0]
    result = []
    for r in rows():
        item = deepcopy(template)
        name, seed, method = r['row_id'], r['model_seed'], r['method']
        item.update(row_id=name, method={'ssl':'PAMF', 'pl':'PAMF-PL', 'star_b':'STAR B'}[method],
            purpose='supplement one independently trained classifier seed under the original data setting',
            config_ref=f'{root}/configs/train__{name}.json', resolved_config_ref=f'{root}/F/{name}/source/resolved_config.json',
            data_overrides=dict(r, views=list(VIEWS)), seeds=dict(template['seeds'], model=seed, evaluation=CHANNEL_SEED),
            seed_notes='Fixed source split and new model seed; weak-channel generator seed fixed independently of model seed.',
            scenario='clean, six practical, three LEO weak views; cross_rx and cross_both',
            epochs=100 if method == 'star_b' else 50, output_root=f'{root}/F/{name}/source',
            log_path=f'{root}/logs/train__{name}.log',
            command=f'{python} -u -m {MODULE} train --config {root}/configs/train__{name}.json',
            expected_artifacts=['fixed final source checkpoint', 'all declared truth-blind predictions', 'independent per-scene score'])
        result.append(item)
    for r in existing_rows():
        item = deepcopy(template)
        name, seed, method = r['row_id'], r['model_seed'], r['method']
        item.update(row_id=name, method={'ssl':'PAMF', 'pl':'PAMF-PL', 'star_b':'STAR B'}[method],
            purpose='reuse seven frozen predictions and add three fixed LEO views for the original classifier seed',
            config_ref=f'{root}/configs/predict__{name}.json', resolved_config_ref=f'{root}/configs/predict__{name}.json',
            data_overrides=dict(r, views=list(VIEWS)), seeds=dict(template['seeds'], model=seed, evaluation=CHANNEL_SEED),
            seed_notes='Original frozen model and seven predictions; weak-channel generator seed is fixed.',
            scenario='clean, six practical, three LEO weak views; cross_rx and cross_both', epochs=0,
            output_root=f'{root}/readouts/{name}/predictions', log_path=f'{root}/logs/predict__{name}.log',
            command=f'{python} -u -m {MODULE} predict --config {root}/configs/predict__{name}.json',
            expected_artifacts=['reused seven-view predictions', 'three additional weak-view predictions', 'independent per-scene score'])
        result.append(item)
    spec['rows'] = result
    spec['notes'] = [
        '24 distinct original settings; new seeds 2026092702/03 for PAMF, PL and STAR B: 144 new classifiers.',
        'Original seed01 checkpoints and seven-view predictions are reused; 72 evaluation-only rows add the three weak views.',
        'For the 16 receiver-count PL settings, seed01 checkpoints and predictions come from the completed adaptive-control run.',
        'All ten views are fixed before each row is independently scored; all scenario summaries contain three classifier seeds.',
        'This matrix is raw recognition only, matching the original supplemental data-setting experiments. No new DURA model is trained.',
        'The DURA comparisons retain the same fixed DURA v1.0 for all classifier seeds; separately running owners remain undisturbed.',
    ]
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--project', required=True); parser.add_argument('--python', required=True)
    args = parser.parse_args()
    spec = create(json.loads(Path(args.template).read_text(encoding='utf-8')), args.project, args.python)
    Path(args.output).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
