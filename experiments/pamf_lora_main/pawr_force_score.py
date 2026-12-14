"""Local truth-last analysis of seven paired LoRa scenes. Scores are descriptive only."""
import csv
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from .pawr_force import ARMS, LIMIT, RUN, SEED, SHARDS, TARGET, VIEWS, declaration, p, read, write
from .five_score import (checked, macro_f1, receive_row, _quiet_child_options, _ssh_program,
                         label_ids, packet_indices, recording)

LABELS = dict(direct='直通',gated='原门控 PAWR-Net',dura='DURA',gain='实增益',forced='强制 PAWR-Net')
NAMES = ['Clean','郊区高仰角','郊区中仰角','郊区低仰角','城市高仰角','城市中仰角','城市低仰角','六景平均']


def receive(workspace,out):
    remote=read(out.parent/'release/submit.json')['run_root']
    if Path(remote).name!=RUN:
        raise ValueError('Unexpected run')
    connection=[_ssh_program(),'-F',str(workspace/'tools/n607_ssh_config'),'-T',
                '-o','BatchMode=yes','-o','ConnectTimeout=10','N607']
    while True:
        try:
            state=json.loads(subprocess.check_output([*connection,f'cat {remote}/state.json'],
                     timeout=25,**_quiet_child_options()))
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            print('Status interrupted',e,flush=True)
            time.sleep(40)
            continue
        if state['status']=='FAILED':
            raise RuntimeError(state)
        if state['status']=='PREDICTIONS_FROZEN' and sorted(state['completed'])==list(range(SHARDS)):
            break
        time.sleep(30)
    write(out/'frozen.json',state,state=True)
    rows={}
    for shard in range(SHARDS):
        folder=receive_row(connection,remote,out,f'shard-{shard}')
        meta=read(folder/'complete.json')
        if meta!=declaration(shard):
            raise ValueError('Incorrect shard')
        for rx,view in meta['pairs']:
            mat=np.load(folder/f'{rx}__{view}.npy',allow_pickle=False)
            if mat.shape!=(LIMIT,5) or not np.isfinite(mat).all() or (rx,view) in rows:
                raise ValueError('Missing or repeated packet block')
            if not np.array_equal(mat[:,:3].astype(np.int64),mat[:,:3]):
                raise ValueError('Noninteger label')
            for col in range(3):
                checked(mat[:,col].astype(np.int64))
            rows[rx,view]=mat
    if len(rows)!=105:
        raise ValueError('Incomplete seven-scene matrix')
    return np.stack([np.stack([rows[rx,v] for rx in TARGET]) for v in VIEWS])


def csv_out(file,headers,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def score(workspace,dataset):
    base=workspace/'local_artifacts'
    out=base/RUN/'readout'
    out.mkdir(exist_ok=True,parents=True)
    z=receive(workspace,out)
    direct=base/p.SAT/'readout'
    prior=base/p.RUN/'readout'
    ref=direct/'predictions'/f'pamf-{SEED}'
    raw=np.stack([np.stack([checked(np.load(ref/f'{rx}__{v}__direct.npy',allow_pickle=False))
                  for rx in TARGET]) for v in VIEWS])
    gated=np.load(prior/f'predictions/sat-{SEED}/pred.npy',allow_pickle=False)
    pred=dict(direct=raw,gated=gated)
    for k,name in enumerate(ARMS):
        pred[name]=z[...,k].astype(np.int64)
    if any(a.shape!=(7,15,2000) for a in pred.values()):
        raise ValueError('Expected frozen rows')
    old={'direct':read(direct/f'scores-pamf-{SEED}.json'),'gated':read(prior/f'scores-sat-{SEED}.json')}
    print('ALL_FROZEN',flush=True)
    labels=[]
    with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
        for i,rx in enumerate(TARGET):
            with recording(archive,f'{rx}_test.h5',out) as h:
                labels.append(label_ids(h,LIMIT)[packet_indices(LIMIT,i)])
    truth=np.stack(labels)
    scores={m:{} for m in pred}
    gate={}
    rows=[]
    diagnostics=[]
    for j,scene in enumerate([*VIEWS,'six']):
        index=slice(1,None) if scene=='six' else j
        data={m:arr[index].reshape(-1) for m,arr in pred.items()}
        y=np.broadcast_to(truth,raw[index].shape).reshape(-1)
        ok=data['direct']==y
        for m,x in data.items():
            correct=x==y
            if m in old and scene!='six' and int(correct.sum())!=old[m]['views'][scene]['correct']:
                raise ValueError('Baseline predictions not paired with current truth')
            f1=macro_f1(y,x) if scene!='six' else np.mean([scores[m][s]['macro_f1'] for s in VIEWS[1:]])
            a=dict(n=len(y),correct=int(correct.sum()),accuracy=float(correct.mean()),macro_f1=float(f1),
                   delta_pp=float(100*(correct.mean()-ok.mean())),fix=int((~ok&correct).sum()),
                   harm=int((ok&~correct).sum()),net=int(correct.sum()-ok.sum()))
            scores[m][scene]=a
            rows.append([NAMES[j],LABELS[m],len(y),a['correct'],100*a['accuracy'],100*a['macro_f1'],
                         a['delta_pp'],a['fix'],a['harm'],a['net']])
        val=z[index,...,3:].reshape(-1,2)
        best=val.max(1)
        active=best>0
        choose_gain=val.argmax(1)==1
        forced=data['forced']
        chosen=np.where(choose_gain,data['gain'],data['dura'])
        replay=np.where(active,forced,data['direct'])
        fix=~ok&(forced==y)
        harm=ok&(forced!=y)
        stats=dict(n=len(y),active=int(active.sum()),gain=int(choose_gain.sum()),
            mean_dura=float(val[:,0].mean()),mean_gain=float(val[:,1].mean()),
            mean_best=float(best.mean()),median_best=float(np.median(best)),p95=float(np.quantile(best,.95)),
            p99=float(np.quantile(best,.99)),accepted_fix=int((active&fix).sum()),
            accepted_harm=int((active&harm).sum()),missed_fix=int((~active&fix).sum()),
            avoided_harm=int((~active&harm).sum()),replay_diff=int((replay!=data['gated']).sum()),
            correction_changed=int((chosen!=forced).sum()),correction_net=int((forced==y).sum()-(chosen==y).sum()),
            chosen_correct=int((chosen==y).sum()))
        gate[scene]=stats
        diagnostics.append([NAMES[j],*stats.values()])
        print(scene,[round(100*scores[m][scene]['accuracy'],4) for m in pred],stats['active'],stats['replay_diff'])
    for arm in ARMS:
        write(out/arm/'scores.json',scores[arm],state=True)
    write(out/'scores.json',dict(run=RUN,seed=SEED,truth_last=True,scores=scores,gate=gate),state=True)
    csv_out(out/'comparison.csv',['场景','输出','判定次数','正确','准确率 (%)','Macro-F1 (%)','相对直通 (百分点)',
            '纠错','翻错','净纠错'],rows)
    csv_out(out/'gate.csv',['场景','判定次数','启用','实增益作参考','DURA平均预测收益','实增益平均预测收益',
           '较高收益均值','较高收益中位数','较高收益P95','较高收益P99','启用后纠错','启用后翻错',
           '直通漏纠错','直通避免翻错','原门控复原差异','方向修正改变预测','方向修正净纠错','所选参考正确'],diagnostics)


if __name__=='__main__':
    score(Path(sys.argv[1]),Path(sys.argv[2]))
