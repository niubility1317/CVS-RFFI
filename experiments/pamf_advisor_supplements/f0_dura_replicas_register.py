"""Fill the experiment registry template for independent F0 DURA lineages."""
import argparse
import json
from pathlib import Path

from .f0_dura_replicas import RUN, G_SEEDS, F_SEEDS, VIEWS, READOUTS

PROJECT='/home/szu2070436088/2510044040/CV-SincNet'
PYTHON='/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python'
RELEASE=f'{PROJECT}/releases/{RUN}-release'
ROOT=f'{PROJECT}/runs/{RUN}'
CONTEXT=f'{PROJECT}/releases/20261027-phase1-pamf-paper-completion-m119-r03-release/context.json'
COMMAND=f'{PYTHON} -u -m experiments.pamf_advisor_supplements.f0_dura_replicas dispatch --config {RELEASE}/runtime.json'


def create(spec):
    spec.update(run_id=RUN,group_id='phase1-dura-f0-replica-variance',
        display_name='论文补充：主划分独立重训 DURA 两种子及三识别器配对',
        description='F0相同合法L/U源数据，从零训练两个DURA八阶段谱系，与原DURA共同接三个冻结PAMF种子。',
        kind='comparison',tags=['PAMF','DURA','independent-restorer','F0','seed-replication'],
        parent_run_ids=['20261021-phase1-T1-DURA-G-lineage-m35-r01','20261027-phase1-pamf-paper-completion-m119-r03'],
        authorization='2026-12-04 用户要求补充所附论文实验并直接启动，包括独立DURA重复。')
    spec['code'].update(commit='Git HEAD at release; see remote runtime.json',checkout='Git branch codex/pamf-paper-full-cohort-20261204',environment=PYTHON,cwd=RELEASE)
    spec['data'].update(dataset='WiSig ManySig',version='20261023 F0 fixed L/U and received IQ',representation='FP32 2x256 normalized IQ',
        contract_ref=CONTEXT,physical_ids_ref=f'{PROJECT}/runs/20261021-phase1-T1-DURA-G-lineage-m35-r01/g_data/F0-LU.npz',
        label_map_ref=CONTEXT,tx_sets_ref=CONTEXT,source_receivers=[1,3,4,6,8],target_receivers=[0,2,5,7,9,10,11],
        source_days=[1,2,3],target_days=[0,1,2,3],roles={'L_s':'source IQ only, 6300 packets','U_s':'source IQ only, 56700 packets; TX labels hidden','V':'unused'},
        train_ratio='original F0 L/U/V=6300/56700/27000',split_id='F0 Main split Phase1',validation_ref=CONTEXT,
        support_query_ref='Phase1 frozen target inference, no support',leo_config_ref='existing seven fixed practical received views')
    spec['permissions'].update(regime='source_only',query_use='test_only',
        claim_scope='Phase1 terrestrial records with simulated practical impairment; benchmark previously exposed')
    spec['checkpoint'].update(initialization='Two independent scratch coarse models followed by own same-contract stage ancestors; no F or target access',
        sources=['Existing F0-LU source-only received/clean paired observations','Three fixed E50 paper F seeds, used only after G freeze',
                 'Existing F0 original DURA and its frozen predictions as comparison'],
        contract_check_ref=CONTEXT,provenance_verdict='Each new G builds from scratch; stage parents are same-run same-contract own ancestors',
        selection_rule='Each G fixed final epoch of each of eight stages; all F/G combinations evaluated; no target selection')
    spec['execution'].update(host='N607',launch_owner='codex-dura-f0-replicas-20261204',
        gpu_policy='<=1 own worker/card and <=2 total CUDA processes including other owners; >=12000 MiB free; one CPU scorer',
        remote_run_root=ROOT,remote_log_root=f'{ROOT}/logs',local_artifact_root=f'automation_reports/CV-SincNet/{RUN}',
        launch_command=COMMAND,stop_rule='Stop new dispatch on source smoke, input contract or technical failure; preserve healthy own workers and all artifacts')
    spec['expected_artifacts']=['smoke.json','pipeline_state.json','G/<G_seed>/source/complete.json',
        'G/<G_seed>/restored/complete.json','readouts/<G_seed,F_seed>/predictions/complete.json',
        'readouts/<G_seed,F_seed>/scores/scores.json','summary.csv']
    spec['metrics_plan'].update(metric_names=['accuracy','macro_f1','repairs','damage','net_correct'],
        dimensions=['G seed','F seed','receiver','transmitter','date','scene','route'],
        prediction_ref=f'{ROOT}/readouts/g<G_seed>-f<F_seed>/predictions',scorer_ref=f'{ROOT}/readouts/g<G_seed>-f<F_seed>/scores')
    spec['rows']=[]
    for g in G_SEEDS:
        source=f'{ROOT}/G/{g}/source'
        spec['rows'].append(dict(row_id=f'G-s{g}',method='Independent same-contract eight-stage DURA lineage',purpose='scratch G source training',
            config_ref=f'{ROOT}/train-{g}.json',resolved_config_ref=f'{source}/config.json',data_overrides={'G_seed':g,'F_access':False},
            seeds={'model':g,'split':392005,'data':392005,'augmentation':2026101901,'support':None,'evaluation':None},
            seed_notes='Source cache fixed across G; seed changes G initialization and source sampling order. Support/evaluation N/A for training.',
            k=None,scenario='source cached matched simulated clean/received pairs',optimizer='AdamW weight_decay 0.0001; reset for registered stage transitions',
            lr='stage warmup to 0.0002 then cosine',epochs=160,fl_rounds=None,budget_ref='8 stages x 20 epochs x 247 updates = 39520',
            output_root=source,log_path=f'{ROOT}/logs/train-{g}.log',command=f'{PYTHON} -u -m experiments.pamf_advisor_supplements.f0_dura_replicas train --config {ROOT}/train-{g}.json',
            expected_artifacts=['eight source checkpoints','SOURCE_FROZEN complete.json']))
        for f in F_SEEDS:
            row=f'g{g}-f{f}';output=f'{ROOT}/readouts/{row}'
            spec['rows'].append(dict(row_id=row,method='New frozen G versus original DURA and raw under fixed PAMF',purpose='matched truth-last G/F cross evaluation',
                config_ref=f'{ROOT}/predict-{g}-{f}.json',resolved_config_ref=f'{ROOT}/predict-{g}-{f}.json',
                data_overrides={'G_seed':g,'F_seed':f,'cross_rx':126000,'cross_both':42000,'views':list(VIEWS),'readouts':list(READOUTS)},
                seeds={'model':f,'split':392005,'data':392005,'augmentation':None,'support':None,'evaluation':None},
                seed_notes=f'F seed={f}; independently trained G seed={g}; observations fixed; no support or new augmentation.',
                k=None,scenario='clean and six practical',optimizer='not applicable; frozen inference',lr='not applicable',epochs=0,fl_rounds=None,
                budget_ref='7 views x two complete target populations; scorer runs only after all row predictions',output_root=output,
                log_path=f'{ROOT}/logs/predict-{g}-{f}.log',command=f'{PYTHON} -u -m experiments.pamf_advisor_supplements.f0_dura_replicas predict --config {ROOT}/predict-{g}-{f}.json',
                expected_artifacts=['all frozen predictions','independent truth-last scores']))
    spec['notes']=['Only two G models are trained; six evaluation rows reuse their frozen checkpoints.',
        'New G lineages are independent by seed but share fixed source IQ and source observation realizations.',
        'The original DURA was produced by the historical R69 lineage; distinguish its training implementation from the new contract-matched lineage.',
        'Do not select or rerun models based on target scores; report all outcomes and original sample units.']
    return spec


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--template',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();spec=create(json.loads(Path(a.template).read_text(encoding='utf-8')))
    Path(a.output).write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
