"""Offline LoRa diagnostics. No truth is opened until every arm and shard is frozen."""
import csv
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from . import pawr_original as archived, pawr_cross as cross, pawr_refit as refit, pawr_force as force, pawr_lora24 as p
from .five_score import (TARGET, VIEWS, LIMIT, checked, macro_f1, receive_row, _quiet_child_options, _ssh_program,
                         label_ids, packet_indices, recording, read, write)

SEED=2026092702
VIEWS7=list(VIEWS)+['six']
LABELS=dict(plain='无增强 E108',sat='星地增强 E112',old='历史增强 E104')
SOURCES=dict(original='历史原版 PAWR-Net V18',direct='直通',dura='本次 DURA',gain='本次实增益含时延校正',native='同权重实增益去额外时延校正',
             forced='本次 PAWR 强制',gated='本次 PAWR 原门控',history='历史正式实增益',
             task='改进实增益',select='改进选择器')


def receive(workspace,out,job):
    remote=read(out.parent/'release/submit.json')['run_root']
    if Path(remote).name!=job.RUN:
        raise ValueError('Wrong run')
    conn=[_ssh_program(),'-F',str(workspace/'tools/n607_ssh_config'),'-T',
          '-o','BatchMode=yes','-o','ConnectTimeout=10','N607']
    while True:
        try:
            state=json.loads(subprocess.check_output([*conn,f'cat {remote}/state.json'],timeout=30,**_quiet_child_options()))
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            print('STATUS',exc,flush=True)
            time.sleep(40)
            continue
        if state['status']=='FAILED':
            raise RuntimeError(state)
        if state['status']=='PREDICTIONS_FROZEN' and sorted(state['completed'])==list(range(job.SHARDS)):
            break
        time.sleep(40)
    write(out/'frozen.json',state,state=True)
    rows={}
    n=len(job.ARMS)
    for k in range(job.SHARDS):
        folder=receive_row(conn,remote,out,f'shard-{k}')
        meta=read(folder/'complete.json')
        if meta!=job.declaration(k):
            raise ValueError('Unexpected release')
        for rx,view in meta['pairs']:
            z=np.load(folder/f'{rx}__{view}.npy',allow_pickle=False)
            if z.shape!=(LIMIT,n+(2 if job==cross else 1)) or (rx,view) in rows or not np.isfinite(z).all():
                raise ValueError('Malformed block')
            if not np.array_equal(z[:,:n].astype(np.int64),z[:,:n]):
                raise ValueError('Non-integer labels')
            for col in range(n):
                checked(z[:,col].astype(np.int64))
            rows[rx,view]=z
    return np.stack([np.stack([rows[rx,v] for rx in TARGET]) for v in VIEWS])


def baseline(base,reader):
    if reader=='old':
        parent=base/cross.HISTORY/'formal/predictions'
        records={}
        for k in range(3):
            folder=parent/f'full_native-{k}'
            meta=read(folder/'complete.json')
            if meta['status']!='PREDICTIONS_FROZEN' or meta['seeds']!=[SEED] or meta['views']!=list(VIEWS):
                raise ValueError('Unknown original row')
            for rx in meta['receivers']:
                with np.load(folder/f'{rx}.npz',allow_pickle=False) as ar:
                    records[rx]=np.stack([ar[v][0,[meta['modes'].index(key) for key in
                                               ('direct','frequency_inphase_native')]] for v in VIEWS])
        z=np.stack([records[rx] for rx in TARGET],2)
        return z[:,0],z[:,1]
    root=base/(p.SAT if reader=='sat' else p.PAM)/'readout/predictions'/f'pamf-{SEED}'
    return np.stack([np.stack([checked(np.load(root/f'{rx}__{v}__direct.npy',allow_pickle=False))
                              for rx in TARGET]) for v in VIEWS])


def summarize(a,b,y):
    if a.shape!=b.shape or a.shape!=(7,15,LIMIT):
        raise ValueError('Unpaired data')
    values={}
    for j,key in enumerate(VIEWS7):
        sl=slice(1,None) if j==7 else j
        target=np.broadcast_to(y,a[sl].shape)
        right,ref=a[sl]==target,b[sl]==target
        f1=macro_f1(target.ravel(),a[sl].ravel()) if j<7 else np.mean([values[s]['macro_f1'] for s in VIEWS[1:]])
        net=right.astype(np.float64)-ref
        # Pair the six repeated observations per physical packet, stratified by RX.
        effect=net.mean(0) if j==7 else net
        pp=float(effect.mean()*100)
        se=100*np.sqrt(effect.var(axis=1,ddof=1).sum()/LIMIT)/len(TARGET)
        values[key]=dict(n=int(ref.size),correct=int(right.sum()),accuracy=float(right.mean()),macro_f1=float(f1),
                         pp=pp,fix=int((right&~ref).sum()),harm=int((ref&~right).sum()),
                         low=float(pp-1.96*se),high=float(pp+1.96*se),
                         rx_pp=(100*effect.mean(1)).tolist(),improved_rx=int((effect.mean(1)>0).sum()))
    return values


def main(workspace,dataset,key):
    job={cross.RUN:cross,refit.RUN:refit,archived.RUN:archived}[key]
    base=workspace/'local_artifacts'
    out=base/key/'readout'
    out.mkdir(exist_ok=True,parents=True)
    z=receive(workspace,out,job)
    pred={k:z[...,i].astype(np.int64) for i,k in enumerate(job.ARMS)}
    for reader in ('plain','sat'):
        pred[reader+'_direct']=baseline(base,reader)
    aux={}
    if job==cross:
        pred['old_direct'],arch=baseline(base,'old')
        aux['historical_label_diff']=int((pred['old_history']!=arch).sum())
        pred['plain_gated']=np.where(z[...,-1]>0,pred['plain_forced'],pred['plain_direct'])
        raw=base/force.RUN/'readout/predictions'
        for i,arm in enumerate(force.ARMS):
            pred['sat_'+arm]=np.stack([np.stack([np.load(raw/f'shard-{force.TASKS.index((rx,v))%force.SHARDS}'/
                            f'{rx}__{v}.npy',allow_pickle=False)[:,i].astype(np.int64) for rx in TARGET]) for v in VIEWS])
        pred['sat_gated']=np.load(base/p.RUN/f'readout/predictions/sat-{SEED}/pred.npy',allow_pickle=False)
        aux['gate_replay_diff']=int((pred['sat_gated']!=np.where(z[...,-1]>0,pred['sat_forced'],pred['sat_direct'])).sum())
        aux['lag_nonzero']=[int((q!=0).sum()) for q in z[...,-2]]
    elif job==archived:
        pred['old_direct'],_=baseline(base,'old')
        aux['edited']=[int(q.sum()) for q in z[...,-1]]
    else:
        if np.any(z[...,-1]<0) or np.any(z[...,-1]>4):
            raise ValueError('Unknown gate selection')
        aux['choices']=[np.bincount(q.astype(int).ravel(),minlength=5).tolist() for q in z[...,-1]]
    print('FROZEN',aux,flush=True)
    labels=[]
    with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
        for i,rx in enumerate(TARGET):
            with recording(archive,f'{rx}_test.h5',out) as h:
                labels.append(label_ids(h,LIMIT)[packet_indices(LIMIT,i)])
    y=np.stack(labels)
    scores={}
    rows=[]
    for arm,a in pred.items():
        reader,method=arm.split('_')
        score=summarize(a,pred[reader+'_direct'],y)
        scores[arm]=score
        if arm in job.ARMS:
            write(out/arm/'scores.json',score,state=True)
        if method=='direct':
            if reader=='old':
                ref=read(base/cross.HISTORY/'formal/scores/scores.json')['readouts']['full_native']['direct'][str(SEED)]['correct_by_scene']
            else:
                ref={v:r['correct'] for v,r in read(base/(p.SAT if reader=='sat' else p.PAM)/
                         f'readout/scores-pamf-{SEED}.json')['views'].items()}
            if any(score[v]['correct']!=ref[v] for v in VIEWS):
                raise ValueError('Prior packet order or truth mismatch')
        for scene,rec in score.items():
            rows.append([LABELS[reader],SOURCES[method],scene,rec['n'],rec['correct'],
                         100*rec['accuracy'],100*rec['macro_f1'],rec['pp'],rec['low'],rec['high'],
                         rec['fix'],rec['harm'],rec['improved_rx']])
        print(arm,score['clean']['accuracy'],score['six']['accuracy'],score['six']['pp'],flush=True)
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['识别器','前端','场景','判定次数','正确','准确率 (%)','Macro-F1 (%)','差值 (pp)',
                    '近似95%下限','近似95%上限','纠错','翻错','改善接收机数'])
        w.writerows(rows)
    if job==cross:
        for r in ('plain','sat'):
            aux[r+'_timing']=summarize(pred[r+'_gain'],pred[r+'_native'],y)
            aux[r+'_weight']=summarize(pred[r+'_history'],pred[r+'_native'],y)
    write(out/'scores.json',dict(run=key,seed=SEED,truth_last=True,aux=aux,scores=scores),state=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
