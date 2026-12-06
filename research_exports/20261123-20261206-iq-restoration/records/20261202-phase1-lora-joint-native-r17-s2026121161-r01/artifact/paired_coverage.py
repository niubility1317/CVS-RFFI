"""Paired coverage of the already frozen target-waveform endpoints."""
import argparse
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_inherited_score as score
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels

parser=argparse.ArgumentParser()
parser.add_argument('--dataset',choices=('lora','wisig'),required=True)
for field in ('screen','previous','output','control-root','historical-root','dataset-root','project'):
    parser.add_argument('--'+field,type=Path,required=field in ('screen','previous','output'))
args=parser.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
    raise ValueError('An independent CPU artifact destination is required')
dataset=args.dataset
views=panels.VIEWS[dataset]
current,new=screen.frozen(args.screen,dataset,**panels.POLICY,views=views)
previous,old=screen.frozen(args.previous,dataset,**panels.POLICY,views=views)
if current!=previous:
    raise ValueError('Coverage requires exactly the same registered physical packets')
for root in (args.screen,args.previous):
    scored=read(root/'screen-score.json')
    if not scored['truth_last'] or scored['views']!=list(views):
        raise ValueError('Coverage requires already scored endpoints')
comparisons=dict(original_anchor={v:new['anchor_'+v] for v in views},
                 windowed_prior={v:old[v] for v in views},
                 unit_front_gain={v:new['refit_local_'+v] for v in views})
def summarize(kind,predictions,truth,*,receiver,seed):
    strong='real_gain' if kind=='lora' else 'dura'
    modes=(('original_anchor','windowed_prior'),
           ('original_anchor','windowed_prior','candidate'),
           ('original_anchor','windowed_prior','candidate','unit_front_gain'),
           ('original_anchor','windowed_prior','candidate','unit_front_gain','direct','real_gain'))
    results={}
    for v in views:
        correct=predictions[strong][v]==truth
        previous_cover=np.logical_or.reduce([predictions[key][v]==truth for key in modes[0]])
        gain=predictions['candidate'][v]==truth
        extra=gain & ~previous_cover
        report=[]
        for listing in modes:
            covered=np.logical_or.reduce([predictions[key][v]==truth for key in listing])
            report.append(dict(endpoints=list(listing),correct=int(covered.sum()),
                               misses_among_strong_correct=int((correct & ~covered).sum()),
                               covered_while_strong_wrong=int((~correct & covered).sum())))
        results[v]=dict(strong_correct=int(correct.sum()),candidate_new_correct=int(extra.sum()),
                        candidate_repaired_strong_only=int((extra & correct).sum()),coverage=report)
    return dict(status='VERIFIED_MATCHED_COVERAGE',scope='already_scored_diagnostic',truth_last=True,
                dataset=kind,receiver=receiver,count=len(truth),strong=strong,views=results)
entry=score.score_lora if dataset=='lora' else score.score_wisig
result=entry(args,current,{v:new[v] for v in views},additional=comparisons,summarize=summarize,views=views)
write(args.output,result)
print(result['status'],dataset,args.output,flush=True)
