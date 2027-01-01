"""Finish only the V statistics missing from R108/R128. No model or target inference."""
import os
from pathlib import Path
import sys

import numpy as np

from tools.pamf_registration_toggle import panel, unit
from . import membership, score
from .source import SEED, SOURCE_RUN, ground_context, read, require, source_rows, write
from .worker import SCENES


PAIRS = {
    '20270102-phase1-pamf-brepel-v-score-wisig-m8-r140': ('20270101-phase1-pamf-brepel-pown-wisig-m8-r108', ["toneB100_e75","stableB100_e75","blendB100_e75","toneB50_e75","stableB50_e75","blendB50_e75","stableB0_e75","blendB0_e75"]),
    '20270102-phase1-pamf-balanced-v-score-wisig-m8-r141': ('20270102-phase1-pamf-balanced-roster-wisig-m8-r128', ["spreadBase_e75","spreadSwap_e75","spreadKeep_e75","spreadBoth_e75","fieldBase_e75","fieldSwap_e75","fieldKeep_e75","fieldBoth_e75"]),
}


def validate(cfg):
    source, rows = PAIRS[cfg['run_id']]
    require(cfg['parent']==source and cfg['rows']==rows and cfg['role']=='V'
            and cfg['model_seed']==SEED and cfg['source_run']==SOURCE_RUN and cfg['steps']==cfg['epochs']==0,
            'Invalid V-only score recovery')


def check_inputs(row, pred, model):
    require(pred['row']==model['row']==row and pred['validation_updates']==0
            and pred['views']==[[s,27000 if i==0 else 1800] for i,s in enumerate(SCENES)]
            and model['epoch']==75 and model['seed']==SEED and model['base']==SOURCE_RUN
            and model['updates']==16650 and model['target_reads']==0 and model['U_truth_read'] is False,
            'Missing E75 freeze or incomplete V panel')


def main(cfg):
    validate(cfg)
    root=Path.cwd()
    project=root.parents[1]
    require(root.name==cfg['run_id']+'-release' and callable(panel) and callable(unit),
            'Wrong release or missing registration helper')
    run=project/'runs'/cfg['run_id']
    parent=project/'runs'/cfg['parent']
    done=read(parent/'status.json')
    require(not done['complete'] and not done['scored'] and sorted(done['failed'])==sorted(cfg['rows']),
            'Reconcile existing scorer before replacement')
    write(run/'started.json',dict(pid=os.getpid(),cwd=str(root),parent=parent.name,role='V'))
    _,c,files=ground_context(project)
    _,order,_,_=source_rows(files,c,'V')
    physical=np.asarray(c['role_ids']['V'])[order[:,:,:20]]
    finished=[]
    for row in cfg['rows']:
        src=parent/row
        out=run/row
        model=read(src/'freeze.json')
        check_inputs(row,read(src/'predicted.json'),model)
        require((src/'gallery_scores.json').is_file() and (src/'virtual_scores.json').is_file()
                and (src/'scores/complete.json').is_file() and
                all(not (src/k).exists() for k in ['member_scores.json','native_member_scores.json','complete.json']),
                'Unexpected failure position or existing results')
        out.mkdir()
        print('SCORING_FROZEN_V',row,flush=True)
        for field,prefix in (('open',''),('native','native_')):
            result=membership.score(row,src,physical,model['thresholds'][field],field=field,
                                    path=src/(prefix+'member_proxy.npy'))
            require(len(result['results'])==65 and len(result['switches'])==39,
                    'Incomplete V role metrics')
            write(out/(prefix+'member_scores.json'),result)
        score.run(row,stored=src)
        finished.append(row)
    write(run/'status.json',dict(parent=parent.name,complete=True,scored=finished,failed=[],
                                 role='V',target_predictions=0,updates=0))
    print('MATRIX_COMPLETE',len(finished),flush=True)


if __name__=='__main__':
    main(read(sys.argv[1]))
