"""Check the same frozen LoRa details on the complementary Clean screen."""

import argparse
from functools import partial
import os
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lifted_detail_run as original
from experiments.pamf_lora_main import dura_real_gain_split_detail_run as split


DATASET = 'lora'
RUN = '20261202-phase1-lora-lifted-detail-clean-replication-s2026121053-r01'
GPU = 5
VIEWS = ('clean',)


def copy_panel(rt):
    panel = read(Path(rt['project'])/'runs'/split.RUNS[DATASET]/'panel.json')
    expected = dict(dataset=DATASET, count=split.COUNTS[DATASET], receiver=split.RECEIVERS[DATASET],
                    seed=split.PANEL_SEEDS[DATASET], status='FIXED_BEFORE_PREDICTION',
                    historic_exposure=True, historical_receiver_fully_screened=True)
    if any(panel.get(key) != value for key, value in expected.items()):
        raise ValueError('Complementary Clean scope differs from the registered split-detail panel')
    return panel


def predict(rt):
    project, run = Path(rt['project']), Path(rt['run_root'])
    archived = project/'runs'/original.RUNS[DATASET]
    if read(archived/'screen-frozen.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('The exact earlier candidate must have a completed frozen prediction archive')
    for name in ('fit.json', 'model.pt'):
        (run/name).symlink_to((archived/name).resolve(strict=True))
    adapt = partial(original.LiftedRecovery, anchor=original.expected(DATASET)['source_anchor'])
    # predict checks the same source contract and runs the real-weight no-query smoke before loading target IQ.
    original.base.predict(rt, fit_contract=original.expected, receivers=split.RECEIVERS, counts=split.COUNTS,
                          views=VIEWS, adapt=adapt, routing=original.ROUTING, screen_anchor='posterior')


def summarize(dataset, predictions, truth, *, receiver, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    candidate = predictions['candidate']['clean']
    accuracy = {name: float(100*(result['clean']==truth).mean()) for name,result in predictions.items()}
    pairs = {name: paired(candidate, result['clean'], truth, seed) for name,result in predictions.items()
             if name != 'candidate'}
    by_tx = {}
    for tx in np.unique(truth):
        mask = truth == tx
        by_tx[str(tx)] = dict(count=int(mask.sum()), accuracy_percent={name:float(100*(p['clean'][mask]==tx).mean())
                                                                     for name,p in predictions.items()})
    return dict(status='CLEAN_DIAGNOSTIC_TRUTH_LAST',dataset=dataset,receiver=receiver,count=len(truth),
                accuracy_percent=accuracy,pairs=pairs,by_tx=by_tx,historic_exposure=True,training_updates=0)


def score(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring requires a new output')
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_lora

    panel, values = screen.frozen(args.screen, DATASET, **split.POLICY, views=VIEWS)
    reference_panel, reference = screen.frozen(args.other_screen, DATASET, **split.POLICY)
    if panel != reference_panel:
        raise ValueError('Both Clean predictions must use the identical frozen physical panel')
    result=score_lora(args,panel,{'clean':values['clean']},views=VIEWS,summarize=summarize,
                      additional={'split_detail':{'clean':reference['clean']},
                                  'same_forward_anchor':{'clean':values['anchor_clean']}})
    write(args.output,result)
    print('LORA_CLEAN_REPLICATION_SCORED',args.output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for name in ('dispatch','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub=sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    truth=sub.add_parser('score')
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root'):
        truth.add_argument('--'+name,type=Path,required=True)
    cmd=p.parse_args()
    if cmd.action=='publish':
        archived=original.RUNS[DATASET]
        files=tuple(f'{archived}/{name}' for name in ('fit.json','model.pt','screen-frozen.json'))
        original.base.publish(cmd.repo,cmd.output,cmd.context,cmd.ssh_config,DATASET,runner=__spec__.name,
                              runs_by_dataset={DATASET:RUN},panel_history=(split.RUNS[DATASET],),additional_sources=files)
        return
    if cmd.action=='score':
        score(cmd)
        return
    rt=read(cmd.runtime)
    if rt['run_id']!=RUN or rt['dataset']!=DATASET:
        raise ValueError('Unexpected LoRa Clean diagnostic')
    if cmd.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(cmd.runtime,rt,__spec__.name,copy_panel,gpu_index=GPU,stages=('predict',))
    else:
        predict(rt)


if __name__=='__main__':
    main()
