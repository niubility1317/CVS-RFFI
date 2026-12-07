"""Register and release a new scratch-trained receiver-agnostic PL matrix."""
import argparse
from pathlib import Path

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_comparison_matrix.plan import ADVISOR, CONTEXT, PAPER
from experiments.star_pamf_practical.publish import publish_bundle
from .plan import COMMAND, PROJECT, PYTHON, RELEASE, ROOT, RUN, row_name, settings


def specification(template, prior):
    template.update(run_id=RUN, group_id='phase1-receiver-agnostic-pl095-practical',
        display_name='Receiver-agnostic RFFI 星地增强及 PL0.95 全对比矩阵',
        description='35 种已登记的 WiSig 数据设置，逐设置三个模型种子，从零训练并独立评分。',
        kind='comparison', stage='Phase1', aliases=[],
        tags=['Receiver-Agnostic RFFI', 'WiSig', 'PL0.95', 'practical', 'comparison'],
        parent_run_ids=[PAPER, ADVISOR, prior['run_id']], replaces_run_id=None,
        authorization='2026-12-07 用户要求星地信道增强和 PL0.95 覆盖全部对比实验并发布。')
    template['code'].update(commit='Git commit pinned in runtime.json', checkout='CVS-RFFI Git release',
                            environment=PYTHON, cwd=str(RELEASE))
    template['data'] = dict(prior['data'])
    template['data']['roles'] = {'L_s':'TX labels visible', 'U_s':'TX labels hidden, used by ordinary PL',
                                 'V':'source validation only'}
    template['permissions'].update(regime='source_only', query_use='test_only',
        external_method_exception='Receiver-agnostic model trained with source-only PL; no target adaptation',
        claim_scope='WiSig source-only receiver domain generalization on matched practical channels')
    template['checkpoint'].update(initialization='scratch_only for every row', sources=[],
        contract_check_ref=str(CONTEXT), provenance_verdict='No identifier checkpoint inherited',
        selection_rule='fixed E50, no target feedback')
    template['execution'].update(host='N607', launch_owner='codex-ra-pl095-20261207',
        gpu_policy='Up to two own GPU workers, one per physical card, >=11000 MiB free and fewer than two compute processes; unknown compute treated as training',
        remote_run_root=str(ROOT), remote_log_root=str(ROOT/'logs'),
        local_artifact_root=f'automation_reports/CV-SincNet/{RUN}', launch_command=' '.join(COMMAND),
        stop_rule='Reject illegal source input or collision; preserve artifacts; after two stage failures block that stage')
    template['expected_artifacts'] = ['jobs.json', 'pipeline_state.json', 'smoke/smoke.json',
        'each source resolved_config.json, epochs.jsonl, model.pt and complete.json',
        'each frozen predictions and independent scores']
    template['metrics_plan'].update(metric_names=['accuracy', 'macro_f1'],
        dimensions=['setting', 'model_seed', 'receiver/date split', 'scene', 'readout'],
        prediction_ref=str(ROOT/'readouts/<row>/predictions'),
        scorer_ref='CPU scorer only after the corresponding predictions freeze')
    original = [r for r in prior['rows'] if r['method'] == 'Receiver-Agnostic RFFI']
    template['rows'] = []
    for setting, info in settings().items():
        example = next(r for r in original if r['row_id'].startswith(setting + '-shen-'))
        for seed in info['seeds']:
            name = row_name(setting, seed)
            source = ROOT/'F'/name/'source'
            config = ROOT/'configs'/f'train__{name}.json'
            row = dict(example)
            row.update(row_id=name, method='Receiver-Agnostic RFFI + PL0.95', purpose=f'Matched {setting}',
                config_ref=str(config), resolved_config_ref=str(source/'resolved_config.json'),
                seeds=dict(model=seed, split=392005, data=392005, augmentation=seed,
                           support=None, evaluation=392005),
                seed_notes='Fixed source/target handles; source PDP RNG model seed +1237; PL sampling seed +2047.',
                output_root=str(ROOT/'readouts'/name), log_path=str(ROOT/'logs'/f'train__{name}.log'),
                command=f'{PYTHON} -u -m experiments.ra_pl095.runner train --config {config}',
                expected_artifacts=['source checkpoint and U acceptance counts', 'frozen predictions', 'independent scores'])
            template['rows'].append(row)
    assert len(template['rows']) == 105 and len({r['row_id'] for r in template['rows']}) == 105
    template['notes'] = [
        'Matched 11 paper and 24 supplementary settings; three identifier seeds each.',
        'Native r04 paper_pdp_half SGD, 50 epochs, fixed E50; satellite CE weight 0.68.',
        'From E26, one U batch per labeled batch, clean IQ, hard PL threshold 0.95 and weight 1; log U exposures and accepted counts.',
        'Supervised comparator is the existing exact setting and seed where available; supplementary seeds 02/03 do not have historical paired comparator rows.',
        'Paper settings: clean and six practical views, three target splits, raw and frozen DURA-LU; supplement settings: raw only and their matched available target splits.',
        'No identifier checkpoint, teacher, target sample or target selection inherited; preserve fixed source-only DURA cache for matched paper readout.'
    ]
    return template


def publish(config, output):
    paths = ['experiments/ra_pl095', 'experiments/pamf_comparison_matrix', 'experiments/shen_wisig',
             'experiments/star_pamf_practical', 'experiments/pamf_advisor_supplements/plan.py',
             'experiments/practical_full_2x2', 'experiments/cric_dura_comparison', 'code/leo_practical',
             f'automation_reports/CV-SincNet/{RUN}/experiment.json']
    return publish_bundle(config, output, run=RUN, project=PROJECT, release=RELEASE, run_root=ROOT,
                          python=PYTHON, command=COMMAND, paths=paths)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    reg = sub.add_parser('register')
    reg.add_argument('--template', type=Path, required=True)
    reg.add_argument('--prior', type=Path, required=True)
    reg.add_argument('--output', type=Path, required=True)
    pub = sub.add_parser('publish')
    pub.add_argument('--ssh-config', type=Path, required=True)
    pub.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'register':
        write(args.output, specification(read(args.template), read(args.prior)))
    else:
        publish(args.ssh_config, args.output)
