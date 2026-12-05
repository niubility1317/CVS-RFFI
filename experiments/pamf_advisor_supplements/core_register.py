"""Register the reduced three-budget classifier and DURA queues."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from . import core_dura_completion as gd
from . import core_f_completion as f


def replace_strings(value, old, new):
    if isinstance(value,str): return value.replace(old,new)
    if isinstance(value,list): return [replace_strings(x,old,new) for x in value]
    if isinstance(value,dict): return {k:replace_strings(v,old,new) for k,v in value.items()}
    return value


def create_f(old, project, python):
    spec=deepcopy(old)
    wanted={r['row_id'] for r in f.rows()}
    spec['rows']=[r for r in spec['rows'] if r['row_id'] in wanted]
    if len(spec['rows'])!=4: raise ValueError('Four missing core classifier rows required')
    spec=replace_strings(spec,f.OLD_MATRIX,f.RUN)
    spec=replace_strings(spec,'experiments.pamf_advisor_supplements.recovery',f.MODULE)
    root=f'{project}/runs/{f.RUN}'
    release=f'{project}/releases/{f.RUN}-release'
    spec.update(run_id=f.RUN,group_id='phase1-core-budget-completion',
        display_name='核心标签预算：补齐 PAMF 与 STAR B 缺失种子',
        description='保留三个标签预算；复用已评分模型，只补 6300 标签预算的四个缺失识别器。',
        parent_run_ids=[f.OLD_MATRIX,'20261205-phase1-pamf-star-b-advisor-m144-r02'],
        replaces_run_id=f.OLD_MATRIX,authorization='2026-12-05 用户要求仅保留核心实验，已完成结果不重跑。')
    spec['code'].update(commit='Git HEAD at release; see runtime.json',environment=python,cwd=release)
    spec['execution'].update(host='N607',launch_owner='codex-core-budget-f-20261205',
        gpu_policy='All GPUs; one own worker per GPU; preserve core G worker; >=8500 MiB prediction/smoke, >=16000 MiB training; fewer than four total CUDA processes',
        remote_run_root=root,remote_log_root=f'{root}/logs',local_artifact_root=f'automation_reports/CV-SincNet/{f.RUN}',
        launch_command=f'{python} -u -m {f.MODULE} dispatch --config {release}/runtime.json',
        stop_rule='Stop new dispatch after source contract, no-query smoke, training, prediction or truth-last scoring technical failure; retain all completed artifacts')
    spec['expected_artifacts']=['smoke.json','F/*/source/complete.json','readouts/*/predictions/complete.json',
        'readouts/*/scores/complete.json','analysis/per_seed.csv','analysis/summary.csv','analysis/complete.json','pipeline_state.json']
    spec['metrics_plan'].update(prediction_ref=f'{root}/readouts',scorer_ref=f'{root}/analysis')
    spec['notes']=['Only budget6300 PAMF/STAR B seeds 2026092702/03 require new continuation or training.',
        'The same-row budget6300 PAMF seed02 E20 prefix is reused; completed scores for all three budgets are read from the previous matrix.',
        'The previously completed eleven-setting paper matrix and all other artifacts are retained.']
    return spec


def create_g(old, project, python):
    spec=deepcopy(old)
    spec['rows']=[r for r in spec['rows'] if r.get('data_overrides',{}).get('setting') in gd.BUDGETS]
    if len(spec['rows'])!=12: raise ValueError('Three G and nine F readout rows required')
    spec=replace_strings(spec,gd.OLD_G,gd.RUN)
    spec=replace_strings(spec,'experiments.pamf_advisor_supplements.contract_dura_completion',gd.MODULE)
    root=f'{project}/runs/{gd.RUN}'
    release=f'{project}/releases/{gd.RUN}-release'
    spec.update(run_id=gd.RUN,group_id='phase1-core-budget-matched-dura',
        display_name='核心标签预算：三个契约匹配 DURA',
        description='三个标签预算各使用一个匹配恢复器，连接该预算三个 PAMF 种子。',
        parent_run_ids=[gd.OLD_G,gd.CORE_F,gd.OLD_F,gd.OLD_F2],replaces_run_id=gd.OLD_G,
        authorization='2026-12-05 用户要求只保留核心，已完成结果不重跑，每个数据契约使用匹配 DURA。')
    spec['code'].update(commit='Git HEAD at release; see runtime.json',environment=python,cwd=release)
    spec['execution'].update(host='N607',launch_owner='codex-core-budget-dura-20261205',
        gpu_policy='All GPUs; one own worker per GPU; preserve core F worker; >=8500 MiB prediction/smoke, >=16000 MiB G training; fewer than four total CUDA processes',
        remote_run_root=root,remote_log_root=f'{root}/logs',local_artifact_root=f'automation_reports/CV-SincNet/{gd.RUN}',
        launch_command=f'{python} -u -m {gd.MODULE} dispatch --config {release}/runtime.json',
        stop_rule='Stop new dispatch after source contract, smoke, G lineage, blind prediction, scoring or parent technical failure; preserve completed artifacts')
    spec['metrics_plan'].update(prediction_ref=f'{root}/readouts',scorer_ref=f'{root}/analysis')
    spec['checkpoint']['initialization']='One source-only G per exact budget contract; reuse existing G if already frozen; no F seed retraining.'
    spec['notes']=['Three source contracts, one fixed G each, and nine fixed PAMF F readouts.',
        'Reuse existing source-only G input selectors and observations; no repeated source cache generation.',
        'Reuse all previously frozen F and raw predictions; only missing 6300-budget F rows come from the core classifier queue.']
    return spec


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--kind',choices=('f','g'),required=True)
    parser.add_argument('--template',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--project',required=True)
    parser.add_argument('--python',required=True)
    args=parser.parse_args()
    old=json.loads(Path(args.template).read_text(encoding='utf-8'))
    result=(create_f if args.kind=='f' else create_g)(old,args.project,args.python)
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
