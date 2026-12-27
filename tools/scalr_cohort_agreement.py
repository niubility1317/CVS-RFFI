"""Known-class error separation on reserved support rotations, with no threshold fitting."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tools.scalr_rotate_support import decisions


def quality(score,correct):
    """Return AUROC for correct predictions, counting ties by half."""
    pos=correct.sum()
    neg=len(correct)-pos
    if min(pos,neg)==0:
        return ''
    return (rankdata(score)[correct].sum()-pos*(pos+1)/2)/(pos*neg)


def gap(distances,pred):
    # Predicted identity vs closest alternative; excludes true labels.
    own=distances[np.arange(len(pred)),pred]
    other=np.where(np.arange(distances.shape[1])==pred[:,None],np.inf,distances).min(1)
    return (other-own)/(other+own).clip(min=1e-12)


def evaluate(cache):
    for rx in ('1-1','14-7'):
        for j in range(7,13):
            with np.load(cache/f'{rx}_{j:03d}.npz',allow_pickle=False) as state:
                data=dict(state)
            for name in ('concord','renew'):
                for scores in list(decisions(data,name))[1:]:
                    n=scores.shape[1]
                    pred=scores.argmax(1)
                    a=gap(data['four'+str(n)],pred)
                    b=gap(data['pamf'+str(n)],pred)
                    pair=np.partition(scores,-2,axis=1)[:,-2:]
                    margin=pair[:,1]-pair[:,0]
                    # Labels only enter the reporting partitions below.
                    y=data['y']
                    for group,mask in [('all',y<n),('old',y<6),('new',(y>=6)&(y<n))]:
                        ok=pred==y
                        row=dict(receiver=rx,order=j,arm=name,classes=n,group=group,
                                 total=int(mask.sum()),correct=int((mask&ok).sum()))
                        for mode,select in [('four',a>0),('pamf',b>0),('both',(a>0)&(b>0)),
                                            ('neither',(a<=0)&(b<=0))]:
                            row[mode+'_kept']=int((mask&select).sum())
                            row[mode+'_correct']=int((mask&select&ok).sum())
                        for mode,value in [('margin',margin),('four',a),('pamf',b),('average',(a+b)/2)]:
                            row[mode+'_auc']=quality(value[mask],ok[mask])
                        yield row


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    rows=list(evaluate(args.cache))
    with args.output.open('x',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
