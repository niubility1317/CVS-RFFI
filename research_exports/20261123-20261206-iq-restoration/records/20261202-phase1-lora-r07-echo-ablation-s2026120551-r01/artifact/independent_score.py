
from pathlib import Path
import argparse
import os
import sys
import numpy as np

sys.path.insert(0,str(Path.cwd()))
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_inherited_score as score
from experiments.pamf_lora_main import dura_real_gain_r07_input_run as helpers
from experiments.pamf_lora_main import dura_real_gain_stage_echo_run as run

p=argparse.ArgumentParser()
p.add_argument('--dataset',choices=('lora','wisig'),required=True)
for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project','archived-unified'):
    p.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output','archived-unified'))
p.add_argument('--ablation',type=Path,required=True)
p.add_argument('--other-ablation',type=Path,required=True)
args=p.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
    raise ValueError('Independent CPU-only scoring in an unused output is required')
d=args.dataset
panel,values=screen.frozen(args.screen,d,**run.POLICY)
other='wisig' if d=='lora' else 'lora'
_,other_values=screen.frozen(args.other_screen,other,**run.POLICY)
helpers.mechanism_readouts(other_values,other,extra=run.base.EXTRAS,counts=run.COUNTS)
extra=helpers.mechanism_readouts(values,d,extra=run.base.EXTRAS,counts=run.COUNTS)
off_panel,off=screen.frozen(args.ablation,d,**run.POLICY)
other_panel,_=screen.frozen(args.other_screen,other,**run.POLICY)
other_off,_=screen.frozen(args.other_ablation,other,**run.POLICY)
if off_panel!=panel or other_off!=other_panel:
    raise ValueError('Expected both same-packet original and echo-disabled panels')
extra['echo_disabled_same_weights']={v:off[v] for v in screen.VIEWS}
root=args.archived_unified
if d=='lora':
    n210=root/panel['receiver']
    idx=np.asarray(panel['blind_order_indices'])
    archived={}
    for v in screen.VIEWS:
        raw=np.load(n210/(v+'.npy'),allow_pickle=False)
        if raw.shape!=(2000,):
            raise ValueError('Archived LoRa blind predictions do not match registered width')
        archived[v]=raw[idx]
else:
    folders=[root/k for k in ('cross_rx','cross_both')]
    ids=np.concatenate([np.load(folder/'ids.npy',allow_pickle=False) for folder in folders])
    if len(ids)!=168000 or len(np.unique(ids))!=168000:
        raise ValueError('Archived formal WiSig predictions must preserve unique physical IDs')
    lookup={key:i for i,key in enumerate(ids.tolist())}
    idx=[lookup[key] for key in panel['physical_ids']]
    archived={v:np.concatenate([np.load(folder/(v+'.npy'),allow_pickle=False) for folder in folders])[idx]
              for v in screen.VIEWS}
upper=10 if d=='lora' else 6
if any(x.shape!=(run.COUNTS[d],) or x.dtype!=np.int16 or ((x<0)|(x>=upper)).any() for x in archived.values()):
    raise ValueError('Malformed historical unified predictions')
extra['original_unified_archived']=archived
if d == 'lora':
    old_root = Path('project:/local_artifacts/20261202-phase1-lora-stage-trust-s2026120501-r01/readback')
    old_panel, old_values = screen.frozen(old_root, d, **run.previous.POLICY)
    if old_panel != panel:
        raise ValueError('Expected previous source-calibrated recovery on the same LoRa rows')
    extra['previous_stage_trust'] = {v: old_values[v] for v in screen.VIEWS}


def subgroup_metrics(predictions, truth, grouping):
    report = {}
    for key in np.unique(grouping):
        mask = grouping == key
        subgroup = {}
        for view in screen.VIEWS:
            correct = {name:(wave[view][mask] == truth[mask]) for name,wave in predictions.items()}
            detail={name:float(100*values.mean()) for name,values in correct.items()}
            net = {name:int(correct['candidate'].sum()-values.sum()) for name,values in correct.items()
                   if name != 'candidate'}
            subgroup[view] = dict(accuracy_percent=detail, candidate_net_vs=net)
        report[str(key)] = dict(count=int(mask.sum()), views=subgroup)
    return report


def summary(kind,predictions,true,*,receiver,seed):
    res=score.finish(kind,predictions,true,receiver=receiver,seed=seed)
    res['clean_pairs']={name:score.paired(predictions['candidate']['clean'],ref['clean'],true,seed)
                        for name,ref in predictions.items() if name!='candidate'}
    res['auxiliary_to_controls'] = {
        branch: {control: {view: score.paired(predictions[branch][view], predictions[control][view], true, seed)
                           for view in screen.VIEWS}
                 for control in ('dura','real_gain')}
        for branch in ('refit_local','refit_posterior')
    }
    res['by_tx'] = subgroup_metrics(predictions, true, true)
    if kind == 'wisig':
        truth_path = (args.project/'runs'/'20260927-phase1-baselines-final-clean-satellite-m5-r01'
                      /'data'/'truth.json')
        truth_index = read(truth_path)
        days = np.asarray([str(truth_index[key]['day']) for key in panel['physical_ids']])
        receivers = {str(truth_index[key]['receiver']) for key in panel['physical_ids']}
        if len(receivers)!=1: raise ValueError('Scoring receiver mapping differs')
        res['receiver_hardware'] = receivers.pop()
        res['by_day'] = subgroup_metrics(predictions,true,days)
    return res

fn=score.score_lora if d=='lora' else score.score_wisig
result=fn(args,panel,{v:values[v] for v in screen.VIEWS},additional=extra,summarize=summary)
result['original_parent_replay_mismatches']={v:int((archived[v]!=values['anchor_'+v]).sum()) for v in screen.VIEWS}
result['candidate_different_from_refit_endpoints']={v:{head:int((values[v]!=values['refit_'+head+'_'+v]).sum())
                                                       for head in ('local','posterior')} for v in screen.VIEWS}
result.update(diagnostic_only=True,echo_weights_unchanged=True)
write(args.output,result)
print('INDEPENDENT_PAIRED_SCORE',d,args.output,flush=True)
