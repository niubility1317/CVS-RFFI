"""Independent source-V verification of multi-peer directional recovery."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from . import adaptive_iq_frontend_confirm as observer
from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import conditioned_iq_recovery_study as previous
from . import evidence_conditioned_identity as earlier
from . import evidence_conditioned_recovery as core
from . import evidence_conditioned_study as fit
from .observation_window_probe import CONFIG
from .observation_gain_exact_source_v_probe import WISIG_GENERATOR, archive_channel, replay_inputs, replay_wisig
from .unified_inherited_v_truth import WISIG_TRUTH, aligned_rows, load_array


CONTROLS=('raw','front_only','prior_spectral','single_peer_reference')
READOUTS=(*CONTROLS,*core.CONSENSUS_MODES,'consensus_guarded','innovation_guarded')


def wisig_v(project):
    return project/'data_caches'/WISIG_TRUTH/'source_cache'/'V'


def panel(project,side):
    prior=[identity.panel(project,side,x)[0] for x in ('first','second','fresh')]
    excluded=np.concatenate((*prior,earlier.panel(project,side)[0]))
    if side=='wisig':
        folder=wisig_v(project)
        physical,rx,day=(load_array(folder,k) for k in ('physical_ids','rx_i','day_i'))
        if len(physical)!=27000 or tuple(np.unique(rx))!=(1,3,4,6,8):
            raise ValueError('Expected the registered complete WiSig source-V cache')
        rng=np.random.default_rng(2026121227)
        use=~np.isin(physical,excluded)
        rows=np.sort(np.concatenate([rng.choice(np.flatnonzero(use&(rx==r)),120,replace=False) for r in np.unique(rx)]))
        values=(physical[rows],rx[rows],day[rows])
    else:
        values=identity.fresh_panel(project,side,excluded)
    if np.intersect1d(values[0],excluded).size:
        raise ValueError('Multi-peer source validation overlaps previous inspection panels')
    return values


def prepare(project,side,root,front):
    ids,rx,day=panel(project,side)
    if side=='wisig':
        folder=wisig_v(project)
        rows=aligned_rows(ids,load_array(folder,'physical_ids'))
        samples=load_array(folder,'iq')[rows]
        clean=samples[:,0]+1j*samples[:,1]
        simulator=archive_channel(project/'releases'/WISIG_GENERATOR/'code'/'leo_practical'/'channel.py')
        def replay(i,scene):
            return replay_wisig(clean[i],rx[i],day[i],ids[i],scene,simulator)
    else:
        clean,replay=replay_inputs(project,side,ids,rx,day)
    model=joblib.load(front/'fitted.joblib')
    policy=json.loads((front/'policy.json').read_text(encoding='utf-8'))
    if model['side']!=side or policy['side']!=side:
        raise ValueError('Frozen front must belong to this dataset')
    for scene in bench.SCENES:
        raw=np.asarray(clean if scene=='clean' else [replay(i,scene)[0] for i in range(len(ids))],dtype=np.complex64)
        y=identity.aligned_receipt(raw,side,scene)
        obs=observer.physical_observations(y,side,model,policy)
        s=np.column_stack((obs['noise_power'][0],obs['interval'].T,obs['enabled'])).astype(np.float32)
        cp,ct=(np.stack(x) for x in zip(*(core.consensus_evidence(row,side) for row in y),strict=True))
        sp,st=(np.stack(x) for x in zip(*(core.peer_evidence(row,side) for row in y),strict=True))
        bench.save_npz(root/f'{scene}.npz',ids=ids,rx=rx,day=day,side=side,scene=scene,raw=raw,y=y,
                       delta=obs['directions'][0],taps=obs['action'],state=s,peer=cp,trust=ct,sp=sp,st=st)
        print('CONSENSUS_SOURCE_V_READY',side,scene,len(ids),flush=True)


def models(side,source,peer,device):
    return (fit.load_net(peer,side,device,expected='peer'),
            [fit.load_net(source/m/'model.pt',side,device,expected=m) for m in core.CONSENSUS_MODES])


@torch.no_grad()
def smoke(project,side,source,peer,baseline):
    device='cuda:0'
    reader=identity.reader(project,side)
    p,networks=models(side,source,peer,device)
    previous.restore_model(baseline,side,device)
    y=torch.randn(1,CONFIG[side]['length'],dtype=torch.complex64,device=device)
    h=torch.zeros(1,9,dtype=y.dtype,device=device);h[:,4]=1.
    s=torch.ones(1,4,device=device)*.1
    for model in (p,*networks):
        result=model(y,-.025*y,h,s,y,torch.ones_like(y.real)*.2)[0]
        output=reader(result)
        if output.shape!=(1,identity.CLASSES_PER_SIDE[side]) or not bool(output.isfinite().all()):
            raise ValueError('Original reader failed the no-query smoke on real frozen weights')
    print('CONSENSUS_REAL_CHECKPOINT_SMOKE_PASS',side,flush=True)


@torch.no_grad()
def predict(project,side,root,source,peer,baseline,guard,batch):
    ids,rx,day=panel(project,side)
    device='cuda:0'
    reader=identity.reader(project,side)
    original=previous.restore_model(baseline,side,device)
    single,networks=models(side,source,peer,device)
    gate=json.loads(guard.read_text(encoding='utf-8'))
    if gate['side']!=side or not np.isfinite(gate['strict_floor']):
        raise ValueError('Only the same-side fitted source guard may be used')
    phases=[]; clean_edits=np.zeros(len(READOUTS),dtype=int)
    for scene in bench.SCENES:
        data=bench.load_npz(root/f'{scene}.npz')
        if (str(data['side'])!=side or str(data['scene'])!=scene
                or any(not np.array_equal(data[k],v) for k,v in (('ids',ids),('rx',rx),('day',day)))):
            raise ValueError('Expected the fresh same-side observations')
        staged=[]
        for pos in range(0,len(ids),batch):
            sl=slice(pos,pos+batch)
            y,d,h,s,p,q,sp,st,raw=(fit.arr_tensor(data[k][sl],device) for k in (*fit.INPUTS,'sp','st','raw'))
            earlier_wave=original(y,d,h,s,torch.zeros(len(y),5,y.shape[-1],device=device))
            one=single(y,d,h,s,sp,st)[0]
            candidates=[net(y,d,h,s,p,q)[0] for net in networks]
            trusted=s[:,:1]/core.power(y).clamp_min(1e-9)>gate['strict_floor']
            restored=(y+d,earlier_wave,one,*candidates,*(torch.where(trusted,w,y) for w in candidates))
            waves=(raw,*(identity.classifier_coordinates(wave,raw,side,scene) for wave in restored))
            if scene=='clean':clean_edits+=np.asarray([int((w!=raw).any(-1).sum()) for w in waves])
            logits=[reader(w) for w in waves]
            if not all(x.shape==(len(raw),identity.CLASSES_PER_SIDE[side]) and bool(x.isfinite().all()) for x in logits):
                raise ValueError('Native head returned invalid scores')
            staged.append(np.asarray([x.argmax(-1).tolist() for x in logits],dtype=np.int16))
        phases.append(np.concatenate(staged,axis=1))
        print('CONSENSUS_ID_FROZEN',side,scene,len(ids),flush=True)
    bench.save_npz(root/'identity-prediction.npz',side=side,ids=ids,rx=rx,day=day,scenes=bench.SCENES,modes=READOUTS,
                   predictions=np.stack(phases),clean_changed=clean_edits)


def score(project,side,root):
    ids,rx,day=panel(project,side)
    saved=bench.load_npz(root/'identity-prediction.npz')
    predictions=saved['predictions']
    if (str(saved['side'])!=side or tuple(saved['scenes'])!=bench.SCENES or tuple(saved['modes'])!=READOUTS
            or any(not np.array_equal(saved[k],v) for k,v in (('ids',ids),('rx',rx),('day',day)))
            or predictions.shape!=(len(bench.SCENES),len(READOUTS),len(ids))
            or predictions.min()<0 or predictions.max()>=identity.CLASSES_PER_SIDE[side]):
        raise ValueError('Independent scorer requires every receiver, scene and readout frozen')
    hit=predictions==identity.source_truth(project,side,ids,rx)[None,None]
    out={}
    for i,mode in enumerate(READOUTS):
        comparisons={}
        for j,base in enumerate(CONTROLS):
            delta=hit[:,i].astype(int)-hit[:,j].astype(int)
            comparisons[base]=dict(practical=bench.paired(delta[1:].mean(0),rx),low_urban=bench.paired(delta[-1],rx),
                                   improved=(delta>0).sum(1).tolist(),harmed=(delta<0).sum(1).tolist())
        out[mode]=dict(total=int(hit[1:,i].sum()),correct=hit[:,i].sum(1).tolist(),
                       clean_changed=int(saved['clean_changed'][i]),comparisons=comparisons)
    bench.write_json(root/'identity-score.json',dict(side=side,packets=len(ids),scenes=bench.SCENES,results=out))
    print('CONSENSUS_INDEPENDENT_ID_SCORE_DONE',side,len(ids),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','smoke','predict','score'))
    p.add_argument('side',choices=CONFIG)
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    for key in ('front','models','peer','baseline','guard'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--batch',type=int,default=24)
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.project,a.side,a.root,a.front)
    elif a.stage=='smoke':smoke(a.project,a.side,a.models,a.peer,a.baseline)
    elif a.stage=='predict':predict(a.project,a.side,a.root,a.models,a.peer,a.baseline,a.guard,a.batch)
    else:score(a.project,a.side,a.root)


if __name__=='__main__':main()
