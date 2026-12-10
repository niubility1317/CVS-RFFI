"""Blind formal inference of the frozen signed-guarded source checkpoints."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np

VIEWS=('clean','practical_high','practical_mid','practical_low_suburban',
       'practical_high_urban','practical_mid_urban','practical_low_urban')
RX=('b200_2','b200_mini_2','b210_2','pluto_2','n210_1','n210_2','n210_3',
    'rtl_2','rtl_3','rtl_4','rtl_5','rtl_6','rtl_7','rtl_8','rtl_9')
SPLITS={'cross_rx':126000,'cross_both':42000}
SHARDS={'wisig0':('wisig',('cross_rx',0,63000)),
        'wisig1':('wisig',('cross_rx',63000,126000)),
        'wisig2':('wisig',('cross_both',0,42000)),
        'lora0':('lora',RX[:8]),'lora1':('lora',RX[8:])}
ARCHIVE='20261129-phase1-shared-jointfailure-formal-s2026112957-r03'
SIGNED='20261210-phase1-signed-parallel-direction-lora-wisig-s2026121081-r01'
WH='20261123-phase1-wisig-r69-paired-main-m6-r01'
F_RUN='20261027-phase1-pamf-repl-shuffled-views-m16-r02'
F_ROW='main_split-repl-shuffled_time-3view-s2026092701.json'
EXPOSURE='local_artifacts/shared_exposed_complementarity_20261129/formal_exposure.json'
TARGET='releases/20261122-phase1-lora-full-aligned-data-r01-release/data/target'
SIMULATOR='releases/pamf_stage2_inference_20261021_r01/code'


def load_json(p):
    return json.loads(p.read_text(encoding='utf8'))


def write_json(p,v):
    with p.open('x',encoding='utf8') as o:
        json.dump(v,o,indent=2)
        o.write('\n')


def write_np(p,a):
    with p.open('xb') as o:
        np.save(o,a,allow_pickle=False)


def archive_meta(project,side):
    root=project/'runs'/ARCHIVE/side
    m=load_json(root/'complete.json')
    mode='dura_v1' if side=='wisig' else 'real_gain'
    if m['status']!='PREDICTIONS_FROZEN' or m['truth_read'] or tuple(m['views'])!=VIEWS or mode not in m['modes']:
        raise ValueError('Frozen historical same-packet primary baseline needed')
    if side=='wisig' and m['splits']!=SPLITS:
        raise ValueError('Unexpected WiSig Main splits')
    if side=='lora' and (tuple(m['receivers'])!=RX or m['count_per_receiver']!=2000):
        raise ValueError('Unexpected LoRa Full population')
    return root,m['modes'].index(mode)


def wisig_inputs(project,split):
    root=project/'runs'/WH/'full_views'/split
    m=load_json(root/'manifest.json')
    cfg=load_json(project/'runs'/F_RUN/'configs'/('predict__'+F_ROW))
    if (m['status']!='VALIDATED_ONCE' or not m['source_target_disjoint']
            or m['channel']!='full/post_sync/noeq' or m['classes']!=cfg['classes']
            or tuple(m['scenes'])!=VIEWS[1:] or m['count']!=SPLITS[split]):
        raise ValueError('Validated formal WiSig contract mismatch')
    with np.load(root/'index.npz',allow_pickle=False) as a:
        ids,ix=a['ids'],a['positions'] if 'positions' in a.files else np.arange(m['count'])
    if ids.shape!=(m['count'],) or ix.shape!=ids.shape or ix.dtype.kind not in 'iu':
        raise ValueError('Formal population order mismatch')
    return ids,ix,m


def native_guard(project,side):
    import torch
    from . import parallel_iq_direction as net
    folder=project/'runs'/SIGNED/side/'models'
    archive=torch.load(folder/'signed_benefit.pt',weights_only=True,map_location='cpu')
    conf=archive['config']
    threshold=load_json(folder/'guard.json')
    if (conf['side'],conf['mode'],conf['options'],conf['seed'],conf['steps'])!=(side,'signed_benefit',4,2026121081,3200):
        raise ValueError('Official source-frozen weights differ')
    if threshold['side']!=side or not np.isfinite(threshold['min_utility']):
        raise ValueError('Official source-frozen guard differs')
    selector=net.Selector(conf['width'],4).cuda().eval().requires_grad_(False)
    selector.load_state_dict(archive['state'],strict=True)

    def restore(fork,y):
        features,strong,proposals=net.geometry(fork(y))
        actions=net.signed_actions(proposals)
        _,logits,utility=selector(features,actions,'signed_benefit')
        choice=torch.arange(4,device=y.device)[None,:,None]==utility.argmax(1,keepdim=True)
        gate=choice&(utility>threshold['min_utility'])
        edits=.8*((logits.softmax(1)[:,1:]*gate)[...,None]*actions).sum(1)
        return strong.flatten(-2),(strong+edits).flatten(-2)

    return net.Fork(project,side),restore


def predict(project,root,shard,batch,workers):
    side,section=SHARDS[shard]
    if side=='lora':
        import sys
        sys.path.insert(0,str(project/SIMULATOR))
        from leo_practical import channel
        actual=Path(channel.__file__).resolve().parent.parent
        expected=(project/SIMULATOR).resolve()
        if actual!=expected:
            raise ValueError(f'LoRa channel initialized from {actual}, expected {expected}')
    import torch
    from . import conditioned_iq_recovery_identity as identity
    from .evidence_conditioned_study import arr_tensor
    baseline,base_col=archive_meta(project,side)
    folder=root/shard
    fork,restore=native_guard(project,side)
    teacher=identity.reader(project,side)
    classes=6 if side=='wisig' else 10
    with torch.no_grad():
        probe=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
        fork.smoke(probe)
        ref,alt=restore(fork,probe)
        if any(teacher(x).shape!=(2,classes) or not bool(x.isfinite().all()) for x in (ref,alt)):
            raise ValueError('No-query real-checkpoint smoke failed')
    print('SIGNED_FORMAL_NO_QUERY_SMOKE_PASS',shard,flush=True)

    def view_predict(obs):
        rows=[]
        with torch.no_grad():
            for start in range(0,len(obs),batch):
                data=np.asarray(obs[start:start+batch])
                if data.ndim==3:
                    data=data[:,0]+1j*data[:,1]
                y=arr_tensor(data,'cuda:0')
                b,c=restore(fork,y)
                active=(c!=b).any(-1)
                before=teacher(b).argmax(1)
                after=before.clone()
                if bool(active.any()):
                    after[active]=teacher(c[active]).argmax(1)
                rows.append(np.asarray([z.tolist() for z in (before,after,active)],dtype=np.int16))
        return np.concatenate(rows,axis=-1)

    def save(path,obs,historic):
        value=view_predict(obs)
        if (value.shape!=(3,len(obs)) or historic.shape!=(len(obs),) or
                value[:2].min()<0 or value[:2].max()>=classes):
            raise ValueError('Formal prediction shape or labels invalid')
        combined=np.stack((historic,value[1],value[0],value[2])).astype(np.int16,copy=False)
        write_np(path,combined)
        print('SIGNED_FORMAL_PREDICTED',shard,path.parent.name,path.stem,len(obs),
              int(value[2].sum()),int((value[0]!=historic).sum()),flush=True)

    if side=='wisig':
        split,a,b=section
        ids,select,m=wisig_inputs(project,split)
        previous=np.load(baseline/split/'ids.npy',allow_pickle=False)
        if not np.array_equal(ids,previous):
            raise ValueError('WiSig historical baseline physical order differs')
        write_np(folder/'ids.npy',ids[a:b])
        for v in VIEWS:
            p=Path(m['clean_ref']) if v=='clean' else Path(m['observations_root'])/(v+'.npy')
            raw=np.load(p,mmap_mode='r',allow_pickle=False)
            if raw.shape[1:]!=(2,256) or raw.dtype!=np.float32:
                raise ValueError('WiSig expected original recorded IQ shape')
            hist=np.load(baseline/split/(v+'.npy'),allow_pickle=False)[base_col,a:b]
            save(folder/(v+'.npy'),raw[select[a:b]],hist)
    else:
        from .full_packet_views import native,target_contract
        from .lora_native_channel import channel_job
        from leo_practical import channel
        target=project/TARGET
        target_contract(target)
        if Path(channel.__file__).resolve().parent.parent != (project/SIMULATOR).resolve():
            raise ValueError('Expected original formal LoRa channel implementation')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for receiver in section:
                path=folder/receiver
                path.mkdir()
                raw=native(target,receiver,2000)
                for v in VIEWS:
                    obs=raw if v=='clean' else np.stack(list(pool.map(partial(channel_job,v,receiver),enumerate(raw))))
                    hist=np.load(baseline/receiver/(v+'.npy'),allow_pickle=False)[base_col]
                    save(path/(v+'.npy'),obs,hist)
    write_json(folder/'complete.json',dict(status='FORMAL_SHARD_FROZEN',shard=shard,
               side=side,section=list(section),views=list(VIEWS),truth_reads=0))


def complete(root,only_side=None):
    for name,(side,section) in SHARDS.items():
        if only_side is not None and side!=only_side:
            continue
        here=root/name
        m=load_json(here/'complete.json')
        if m!=dict(status='FORMAL_SHARD_FROZEN',shard=name,side=side,section=list(section),views=list(VIEWS),truth_reads=0):
            raise ValueError('All prediction shards must be frozen before truth')
        for p,count in ([(here,section[2]-section[1])] if side=='wisig' else [(here/r,2000) for r in section]):
            for view in VIEWS:
                x=np.load(p/(view+'.npy'),mmap_mode='r',allow_pickle=False)
                if x.shape!=(4,count) or x.dtype!=np.int16 or x[:3].min()<0 or x[:3].max()>=(6 if side=='wisig' else 10) or not np.isin(x[3],(0,1)).all():
                    raise ValueError('Malformed complete prediction shard')


def scoring_summary(pred,labels,rx,day,held,side):
    from .shared_formal_score_core import summarize
    title='original_dura_v1' if side=='wisig' else 'official_native_real_gain'
    out={}
    for name,keep in [('full',np.ones(len(labels),dtype=bool)),('development_excluded',held)]:
        out[name]=summarize(pred[:,:2,keep],labels[keep],rx[keep],day[keep],(title,'signed_guarded'))
        if not np.array_equal(pred[:,0,keep],pred[:,2,keep]):
            out[name]['same_execution']=summarize(pred[:,[2,1]][:,:,keep],labels[keep],rx[keep],day[keep],
                                                   (title,'signed_guarded'))
    return dict(status='ANALYZED',truth_last=True,side=side,baseline=title,n=len(labels),views=VIEWS,
                baseline_replay_disagreements=(pred[:,0]!=pred[:,2]).sum(1).tolist(),
                changed=(pred[:,3]>0).sum(1).tolist(),results=out)


def score_wisig(project,root,output):
    complete(root,'wisig')
    exp=load_json(project/EXPOSURE)
    cfg=load_json(project/'runs'/F_RUN/'configs'/('score__'+F_ROW))
    data,labels,receivers,days,hold=[],[],[],[],[]
    for name,(side,section) in SHARDS.items():
        if side!='wisig':
            continue
        split,a,b=section
        ids=np.load(root/name/'ids.npy',allow_pickle=False)
        registered,_,_=wisig_inputs(project,split)
        if not np.array_equal(ids,registered[a:b]):
            raise ValueError('Wrong frozen WiSig physical rows')
        truth=load_json(Path(cfg['tests'][split]['truth']))
        rows=[truth[str(i)] for i in ids]
        labels.extend(r['label'] for r in rows)
        receivers.extend(str(r['receiver']) for r in rows)
        days.extend(str(r['day']) for r in rows)
        hold.extend(~np.isin(ids,np.asarray(exp['wisig_cross_rx_ids'])) if split=='cross_rx' else np.ones(len(rows),bool))
        data.append(np.stack([np.load(root/name/(v+'.npy'),allow_pickle=False) for v in VIEWS]))
    write_json(output,scoring_summary(np.concatenate(data,axis=-1),np.asarray(labels),np.asarray(receivers),
                                      np.asarray(days),np.asarray(hold,bool),'wisig'))


def score_lora(archive,root,output):
    import tempfile
    import zipfile
    from .data import recording,packet_indices,label_ids

    complete(root,'lora')
    pred,labels,rx,held=[],[],[],[]
    with tempfile.TemporaryDirectory(prefix='official_lora_truth_') as temp,zipfile.ZipFile(archive) as z:
        for i,r in enumerate(RX):
            shard='lora0' if r in SHARDS['lora0'][1] else 'lora1'
            with recording(z,r+'_test.h5',Path(temp)) as h5:
                labels.append(label_ids(h5,2000)[packet_indices(2000,i)])
            pred.append(np.stack([np.load(root/shard/r/(v+'.npy'),allow_pickle=False) for v in VIEWS]))
            rx.extend([r]*2000)
            held.extend([not (r=='b200_2' and j<1200) for j in range(2000)])
    write_json(output,scoring_summary(np.concatenate(pred,axis=-1),np.concatenate(labels),np.asarray(rx),
                       np.full(len(rx),'date_unavailable'),np.asarray(held,bool),'lora'))


def main():
    import os
    d=argparse.ArgumentParser(description=__doc__)
    d.add_argument('stage',choices=('predict','validate','score-wisig','score-lora'))
    d.add_argument('project',type=Path)
    d.add_argument('root',type=Path)
    d.add_argument('--shard',choices=tuple(SHARDS))
    d.add_argument('--batch',type=int,default=72)
    d.add_argument('--workers',type=int,default=5)
    d.add_argument('--output',type=Path)
    d.add_argument('--truth-archive',type=Path)
    a=d.parse_args()
    if a.stage=='predict':
        if a.shard is None or a.truth_archive is not None:
            d.error('Prediction only accepts registered observation and shard handles')
        predict(a.project,a.root,a.shard,a.batch,a.workers)
    elif a.stage=='validate':
        complete(a.root)
        print('SIGNED_FORMAL_ALL_PREDICTIONS_FROZEN',flush=True)
    elif os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Independent CPU scoring process required')
    elif a.stage=='score-wisig':
        score_wisig(a.project,a.root,a.output)
    else:
        score_lora(a.truth_archive,a.root,a.output)


if __name__=='__main__':
    main()
