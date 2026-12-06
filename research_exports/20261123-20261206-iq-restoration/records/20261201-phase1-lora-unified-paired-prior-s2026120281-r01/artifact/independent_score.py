
from pathlib import Path
import argparse
import os
import sys
import numpy as np

sys.path.insert(0,str(Path.cwd()))
from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_inherited_score as score
from experiments.pamf_lora_main import dura_real_gain_r07_input_run as helpers
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as run

p=argparse.ArgumentParser()
p.add_argument('--dataset',choices=('lora','wisig'),required=True)
for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project','archived-unified'):
    p.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output','archived-unified'))
args=p.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
    raise ValueError('Independent CPU-only scoring in an unused output is required')
d=args.dataset
panel,values=screen.frozen(args.screen,d,**run.POLICY)
other='wisig' if d=='lora' else 'lora'
_,other_values=screen.frozen(args.other_screen,other,**run.POLICY)
helpers.mechanism_readouts(other_values,other,extra=run.base.EXTRAS,counts=run.COUNTS)
extra=helpers.mechanism_readouts(values,d,extra=run.base.EXTRAS,counts=run.COUNTS)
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

def summary(kind,predictions,true,*,receiver,seed):
    res=score.finish(kind,predictions,true,receiver=receiver,seed=seed)
    res['clean_pairs']={name:score.paired(predictions['candidate']['clean'],ref['clean'],true,seed)
                        for name,ref in predictions.items() if name!='candidate'}
    return res

fn=score.score_lora if d=='lora' else score.score_wisig
result=fn(args,panel,{v:values[v] for v in screen.VIEWS},additional=extra,summarize=summary)
result['original_parent_replay_mismatches']={v:int((archived[v]!=values['anchor_'+v]).sum()) for v in screen.VIEWS}
result['candidate_different_from_refit_endpoints']={v:{head:int((values[v]!=values['refit_'+head+'_'+v]).sum())
                                                       for head in ('local','posterior')} for v in screen.VIEWS}
write(args.output,result)
print('INDEPENDENT_PAIRED_SCORE',d,args.output,flush=True)
