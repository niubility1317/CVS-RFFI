"""Post-score paired attribution for the fixed WiSig preamble experiment."""
import argparse
import csv
from pathlib import Path
import numpy as np
from experiments.osr.held_score import load


def paired_source(root,truth,out):
    records = load(root)
    with np.load(truth,allow_pickle=False) as t:
        ix = (t['rx_i']==8)&(t['day_i']!=1)
        device = dict(zip(t['ids'][ix].tolist(),t['tx'][ix].tolist()))
    assert len(device)==420 and set(device)==set(records['raw','novel']['ids'])
    rows = []
    for path in ('raw','dura'):
        neg = records[path,'novel']
        roster = np.array([device[i] for i in neg['ids']])
        for tx in np.unique(roster):
            row = dict(path=path,tx=tx,n_unknown=int((roster==tx).sum()),n_known=288)
            for name in ('base','offset_update','tail_update'):
                j = list(neg['arms']).index('r11_'+name)
                u = neg['scores'][roster==tx,j]
                k = records[path,'known']['scores'][:,j]
                pair = k[:,None]-u[None,:]
                row[name+'_auc'] = float((pair>0).mean()+.5*(pair==0).mean())
                row[name+'_rejected'] = int((u<0).sum())
            row['gain_offset'] = row['offset_update_auc']-row['base_auc']
            row['gain_tail'] = row['tail_update_auc']-row['offset_update_auc']
            rows.append(row)
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('root','truth','out'):
        parser.add_argument(key,type=Path)
    paired_source(**vars(parser.parse_args()))
