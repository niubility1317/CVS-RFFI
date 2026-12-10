"""Apply frozen candidates and validate the native default heads in an unused source-V panel."""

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
from . import evidence_conditioned_recovery as network
from . import evidence_conditioned_study as fit
from .observation_window_probe import CONFIG
from .observation_gain_exact_source_v_probe import replay_inputs


CONTROLS = ('raw','front_only','prior_spectral')
VARIANTS = (*network.MODES,'operator_noise_only','joint_noise_only','operator_guarded','joint_guarded')


def panel(project, side):
    prior = [identity.panel(project,side,key)[0] for key in ('first','second','fresh')]
    excluded = np.concatenate(prior)
    ids,rx,day = identity.fresh_panel(project,side,excluded)
    if np.intersect1d(ids,excluded).size:
        raise ValueError('Fresh panel overlaps the preceding source-V work')
    return ids,rx,day


def prepare(project,side,root,front_dir):
    ids,rx,day = panel(project,side)
    clean,replay = replay_inputs(project,side,ids,rx,day)
    frontend = joblib.load(front_dir/'fitted.joblib')
    policy = json.loads((front_dir/'policy.json').read_text(encoding='utf-8'))
    if frontend['side']!=side or policy['side']!=side:
        raise ValueError('Expected same-side frozen frontend before blind prediction')
    for scene in bench.SCENES:
        raw = np.asarray(clean if scene=='clean' else [replay(i,scene)[0] for i in range(len(ids))],dtype=np.complex64)
        y = identity.aligned_receipt(raw,side,scene)
        observed = observer.physical_observations(y,side,frontend,policy)
        state = np.column_stack((observed['noise_power'][0],observed['interval'].T,observed['enabled'])).astype(np.float32)
        peer,trust = (np.stack(a) for a in zip(*(network.peer_evidence(w,side) for w in y),strict=True))
        bench.save_npz(root/f'{scene}.npz',ids=ids,rx=rx,day=day,scene=scene,side=side,
                       raw=raw,y=y,delta=observed['directions'][0],taps=observed['action'],state=state,peer=peer,trust=trust)
        print('SOURCE_V_OBSERVATIONS_READY',side,scene,len(ids),flush=True)


@torch.no_grad()
def smoke(project,side,models,base):
    device='cuda:0'
    readout=identity.reader(project,side)
    n=CONFIG[side]['length']
    rng=np.random.default_rng(fit.MODEL_SEED)
    y=fit.arr_tensor(rng.normal(size=(1,n))+1j*rng.normal(size=(1,n)),device)
    h=torch.zeros(1,9,dtype=y.dtype,device=device);h[:,4]=1.
    state=torch.ones(1,4,device=device)*.1
    scores=[]
    for mode in network.MODES:
        model=fit.load_net(models/mode/'model.pt',side,device)
        out,*_=model(y,.03*y,h,state,y,torch.ones_like(y.real)*.2)
        scores.append(readout(out))
        if out.shape!=y.shape:
            raise ValueError('Recovery changed the dataset native shape')
    previous.restore_model(base,side,device)
    if not all(s.shape==(1,identity.CLASSES_PER_SIDE[side]) and bool(s.isfinite().all()) for s in scores):
        raise ValueError('Real checkpoint and native default head smoke failed')
    print('REAL_NO_QUERY_SMOKE_PASS',side,flush=True)


@torch.no_grad()
def predict(project,side,root,models,base,gate_path,batch):
    ids,rx,day=panel(project,side)
    classifier=identity.reader(project,side)
    device='cuda:0'
    weights={mode:fit.load_net(models/mode/'model.pt',side,device) for mode in network.MODES}
    prior=previous.restore_model(base,side,device)
    selection=json.loads(gate_path.read_text(encoding='utf-8'))
    if selection['side'] != side:
        raise ValueError('Correction guard must come from the same legal source data')
    gate=float(selection['severity_p65'])
    expected=(*CONTROLS,*VARIANTS)
    predictions=[]
    clean_changed=np.zeros(len(expected),dtype=int)
    for scene in bench.SCENES:
        data=bench.load_npz(root/f'{scene}.npz')
        if (str(data['scene'])!=scene or str(data['side'])!=side
                or any(not np.array_equal(data[k],v) for k,v in (('ids',ids),('rx',rx),('day',day)))):
            raise ValueError('Received archive does not match frozen evaluation panel')
        results=[]
        for start in range(0,len(ids),batch):
            sl=slice(start,start+batch)
            y,d,h,s,p,q=(fit.arr_tensor(data[key][sl],device) for key in fit.INPUTS)
            raw=fit.arr_tensor(data['raw'][sl],device)
            original=prior(y,d,h,s,torch.zeros(len(y),5,y.shape[-1],device=device))
            novel={mode:model(y,d,h,s,p,q) for mode,model in weights.items()}
            strong=s[:,:1]/network.power(y).clamp_min(1e-9)>=gate
            outputs=(y+d,original,*(novel[mode][0] for mode in network.MODES),
                     *(novel[mode][1] for mode in ('operator','joint')),
                     *(torch.where(strong,novel[mode][0],y) for mode in ('operator','joint')))
            waves=(raw,*(identity.classifier_coordinates(out,raw,side,scene) for out in outputs))
            if scene=='clean':
                clean_changed+=np.asarray([int((wave!=raw).any(-1).sum()) for wave in waves])
            logits=[classifier(wave) for wave in waves]
            if not all(s.shape==(len(raw),identity.CLASSES_PER_SIDE[side]) and bool(s.isfinite().all()) for s in logits):
                raise ValueError('Unexpected classifier readout')
            results.append(np.asarray([s.argmax(-1).tolist() for s in logits],dtype=np.int16))
        predictions.append(np.concatenate(results,axis=1))
        print('SOURCE_V_SCENE_FROZEN',side,scene,len(ids),flush=True)
    bench.save_npz(root/'identity-prediction.npz',ids=ids,rx=rx,day=day,side=side,
                   modes=expected,scenes=bench.SCENES,predictions=np.stack(predictions),clean_changed=clean_changed)


def score(project,side,root):
    ids,rx,day=panel(project,side)
    cache=bench.load_npz(root/'identity-prediction.npz')
    expected=(*CONTROLS,*VARIANTS)
    prediction=cache['predictions']
    if (str(cache['side'])!=side or tuple(cache['modes'])!=expected or tuple(cache['scenes'])!=bench.SCENES
            or any(not np.array_equal(cache[k],v) for k,v in (('ids',ids),('rx',rx),('day',day)))
            or prediction.shape!=(len(bench.SCENES),len(expected),len(ids))
            or prediction.min()<0 or prediction.max()>=identity.CLASSES_PER_SIDE[side]):
        raise ValueError('Identity truth remains isolated until every scene and readout is frozen')
    correct=prediction==identity.source_truth(project,side,ids,rx)[None,None]
    report={}
    for i,mode in enumerate(expected):
        results={}
        for comparator in CONTROLS:
            j=expected.index(comparator)
            improved=correct[:,i]&~correct[:,j]
            harmed=~correct[:,i]&correct[:,j]
            delta=improved.astype(int)-harmed.astype(int)
            results[comparator]=dict(improved=improved.sum(1).tolist(),harmed=harmed.sum(1).tolist(),
                                     practical=bench.paired(delta[1:].mean(0),rx),
                                     low_urban=bench.paired(delta[-1],rx))
        report[mode]=dict(correct=correct[:,i].sum(1).tolist(),total=int(correct[1:,i].sum()),comparisons=results,
                          clean_changed=int(cache['clean_changed'][i]))
    bench.write_json(root/'identity-score.json',dict(side=side,packets=len(ids),scenes=bench.SCENES,results=report))
    print('INDEPENDENT_SOURCE_V_SCORE_COMPLETE',side,len(ids),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','smoke','predict','score'))
    p.add_argument('side',choices=CONFIG)
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    for ref in ('front','models','baseline','guard'):
        p.add_argument('--'+ref,type=Path)
    p.add_argument('--batch',type=int,default=24)
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.project,a.side,a.root,a.front)
    elif a.stage=='smoke':smoke(a.project,a.side,a.models,a.baseline)
    elif a.stage=='predict':predict(a.project,a.side,a.root,a.models,a.baseline,a.guard,a.batch)
    else:score(a.project,a.side,a.root)


if __name__=='__main__':
    main()
