"""Matched decisions, restricted to independently scored complete rows."""
import csv
import zipfile
import numpy as np

from .pawr_lora24_summary import RUN, STAR, PAM, SAT, SEEDS, VIEWS, direct, read, NAMES, SCENES
from .five_score import TARGET, LIMIT, recording, label_ids, packet_indices, checked


def paired_events(base, dataset, dest):
    root=base/RUN/'readout'
    for method in NAMES:
        for seed in SEEDS:
            score=read(root/f'scores-{method}-{seed}.json')
            if score['run_id']!=RUN or not score['truth_last'] or set(score['views'])!=set(VIEWS):
                raise ValueError('Unscored row')
    with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
        labels=[]
        for i,rx in enumerate(TARGET):
            with recording(archive,f'{rx}_test.h5',root) as h:
                labels.append(label_ids(h,LIMIT)[packet_indices(LIMIT,i)])
    y=np.stack(labels)
    with (dest/'paired_events.csv').open('w',encoding='utf-8-sig',newline='') as f:
        output=csv.writer(f)
        output.writerow(['方法','识别器种子','场景','包数','预测改变','纠错','翻错','净纠错'])
        for method,label in NAMES.items():
            origin=dict(star=STAR,pamf=PAM,sat=SAT).get(method,direct.RUN)
            alias=dict(star='star_b',pamf='pamf',sat='pamf',author='pl').get(method,method)
            for seed in SEEDS:
                d=base/origin/'readout'
                old=read(d/f'scores-{alias}-{seed}.json')
                after=read(root/f'scores-{method}-{seed}.json')
                z=np.load(root/f'predictions/{method}-{seed}/pred.npy',allow_pickle=False)
                for j,v in enumerate(VIEWS):
                    x=np.stack([checked(np.load(d/f'predictions/{alias}-{seed}/{rx}__{v}__direct.npy',
                                                allow_pickle=False)) for rx in TARGET])
                    before_ok,after_ok=x==y,z[j]==y
                    if (before_ok.sum()!=old['views'][v]['correct'] or
                            after_ok.sum()!=after['views'][v]['correct']):
                        raise ValueError('Prediction order differs')
                    good=(~before_ok & after_ok).sum()
                    bad=(before_ok & ~after_ok).sum()
                    output.writerow([label,seed,SCENES[j],y.size,(x!=z[j]).sum(),good,bad,good-bad])


if __name__=='__main__':
    from pathlib import Path
    import sys
    paired_events(*map(Path,sys.argv[1:]))
