"""Register 24 contract-matched restorers and three frozen F readouts each."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .contract_dura_completion import ADVISOR, F_SEEDS, G_SEED, LINEAGE, MODULE, PARENT_RUN, RUN, VIEWS, settings


def create(old, project, python):
    spec=deepcopy(old)
    root=f'{project}/runs/{RUN}'
    release=f'{project}/releases/{RUN}-release'
    spec.update(run_id=RUN,group_id='phase1-advisor-contract-dura-three-F',
        display_name='导师补实验：逐契约 DURA 与 PAMF 三识别器种子',
        description='24 个固定源数据契约各用一个匹配 DURA，配对三个 PAMF 识别器种子和固定测试波形。',
        parent_run_ids=[PARENT_RUN,ADVISOR,LINEAGE],replaces_run_id=None,
        authorization='2026-12-05 用户要求所有未完成的三种子实验使用各自契约匹配的 DURA，已完成结果直接复用。')
    spec['tags']=['PAMF','DURA','contract-matched','three-model-seeds','advisor']
    spec['code'].update(commit='Git HEAD at release; see runtime.json',environment=python,cwd=release)
    spec['data'].update(contract_ref=f'{project}/runs/{ADVISOR}/data/<setting>/source_contract.json',
        roles={'L_s':'source IQ; TX labels hidden to G','U_s':'source IQ; TX labels hidden to G',
               'V':'source validation only; excluded from G training','target':'fixed blind predictions; independent truth-last score'},
        leo_config_ref='Fixed clean, six practical and three weak-LEO views',capsule_id=None,split_id=None)
    spec['permissions'].update(regime='source_only',query_use='test_only',
        claim_scope='Fixed Phase1 matched source roles and cross-receiver/date test populations')
    spec['checkpoint'].update(initialization='One G per distinct source contract; source-only eight-stage lineage from scratch; reuse physical-role-equivalent original F0 G for leaveD0',
        sources=['Existing source-only G paired-IQ caches',f'{LINEAGE}: original G lineage algorithm and observation caches',
                 'Original F0 DURA-LU when source role physical IDs, receivers, days and classes match',
                 f'{PARENT_RUN}: fixed same-contract PAMF E50 checkpoints and raw predictions'],
        provenance_verdict='Each G source L/U/V physical role matches the classifier contract; no G TX labels, F outputs or target access',
        selection_rule='Fixed final G R69 and all three F seeds; no target-dependent selection')
    spec['execution'].update(host='N607',launch_owner='codex-advisor-contract-dura-20261205',
        gpu_policy='All GPUs eligible; <=1 own worker per card; preserve other owners; >=8500 MiB for inference/smoke and >=16000 MiB for G training; fewer than four total CUDA processes',
        remote_run_root=root,remote_log_root=f'{root}/logs',local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=f'{python} -u -m {MODULE} dispatch --config {release}/runtime.json',
        stop_rule='Stop new work on source contract, source-only smoke, G lineage, blind prediction, scorer, or parent technical failure; preserve prior outputs and unrelated work')
    spec['expected_artifacts']=['smoke.json','G/<setting>/source/complete.json or original F0 G reference',
        'G/<setting>/restored/complete.json','readouts/<row>/predictions/complete.json',
        'readouts/<row>/scores/complete.json','analysis/per_seed.csv','analysis/summary.csv','pipeline_state.json']
    spec['metrics_plan'].update(metric_names=['accuracy','macro_f1','repairs','damage','net_correct'],
        dimensions=['setting','F model seed','population','scene','TX','RX','date','raw/DURA-LU'],
        prediction_ref=f'{root}/readouts',scorer_ref=f'{root}/analysis')
    template=old['rows'][0]
    rows=[]
    for item in settings():
        setting=item['setting']
        row=deepcopy(template)
        name=f'{setting}-G-LU'
        row.update(row_id=name,method='DURA source-only',
            purpose='one fixed source-contract restorer shared by all three PAMF seeds',
            config_ref=f'{root}/configs/train_g__{setting}.json' if setting!='leaveD0' else 'Original F0 G physical-role-equivalent reuse',
            resolved_config_ref=f'{root}/G/{setting}/source/config.json' if setting!='leaveD0' else 'Original F0 G source contract',
            data_overrides=dict(item,restorer_roles='L_s+U_s, hidden TX labels'),
            seeds=dict(template['seeds'],model=G_SEED),seed_notes='One G training seed per contract; same G is shared by three F seeds.',
            scenario='source-only eight-stage G; then clean and all nine channels',epochs=160,
            output_root=f'{root}/G/{setting}/source',log_path=f'{root}/logs/train_g__{setting}.log',
            command=f'{python} -u -m {MODULE} train_g --config {root}/configs/train_g__{setting}.json',
            expected_artifacts=['fixed final source-only R69 or source-equivalent original F0 G','same-observation restored-IQ cache'])
        rows.append(row)
        for seed in F_SEEDS:
            row=deepcopy(template)
            name=f'{setting}-ssl-s{seed}'
            row.update(row_id=name,method='PAMF + contract-matched DURA',
                purpose='reuse fixed F and raw predictions; evaluate one shared matching G',
                config_ref=f'{root}/configs/predict__{name}.json',resolved_config_ref=f'{root}/configs/predict__{name}.json',
                data_overrides=dict(item,views=list(VIEWS)),seeds=dict(template['seeds'],model=seed),
                seed_notes='Fixed F model seed; the same fixed source-contract G is shared across all three.',
                scenario='clean, six practical, three weak-LEO; cross_rx and cross_both',epochs=0,
                output_root=f'{root}/readouts/{name}',log_path=f'{root}/logs/predict__{name}.log',
                command=f'{python} -u -m {MODULE} predict --config {root}/configs/predict__{name}.json',
                expected_artifacts=['fixed raw and matched-G predictions','independent per-scene score'])
            rows.append(row)
    spec['rows']=rows
    spec['notes']=['24 settings, one G per contract and 72 fixed PAMF F readouts.',
        'Reuse the original F0 G and seven restored views for leaveD0 after physical-role and test-ID checks.',
        'Other G lineages use only cached source IQ and the registered source physical roles; no TX labels, trained F or target data.',
        'All raw predictions and any already-completed classifiers are reused; every G+F prediction is independently truth-last scored.']
    return spec


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--template',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--project',required=True)
    parser.add_argument('--python',required=True)
    args=parser.parse_args()
    spec=create(json.loads(Path(args.template).read_text(encoding='utf-8')),args.project,args.python)
    Path(args.output).write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
