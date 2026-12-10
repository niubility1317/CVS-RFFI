"""Source-only, packet-RMS matched direction and dose interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import parallel_iq_direction as net
from . import parallel_iq_study as previous

SOURCE_PANEL='20261210-phase1-physical-iq-components-lora-wisig-s2026121107-r01'
FROZEN_DOSE='20261210-phase1-calibrated-dose-grid-lora-wisig-s2026121097-r01'
DIRECTIONS=('grid','reverse_grid','gain','budget')
DOSES=(.003,.01,.03)
NAMES=('strong','grid_original',*(f'{k}_{i}' for k in DIRECTIONS for i in range(len(DOSES))))


def load(project,run,side,mode):
    root=project/'runs'/run/side/'models'
    saved=torch.load(root/f'{mode}.pt',weights_only=True,map_location='cpu')
    cfg=saved['config']
    if cfg['mode']!=mode or cfg['side']!=side:
        raise ValueError('Frozen same-domain checkpoint mismatch')
    model=net.make_selector(cfg['width'],cfg['options'],mode).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['state'],strict=True)
    gate=json.loads((root/f'{mode}-guard.json').read_text(encoding='utf8'))
    if gate['side']!=side or not np.isfinite(gate['min_utility']):
        raise ValueError('Invalid source gate')
    return model,gate['min_utility']


def action(model,features,proposals,mode,threshold):
    _,rank,utility=model(features,proposals,mode)
    return net.guarded_action(rank,utility,proposals,threshold,fixed_dose=True)[0]


def packet_rms(z):
    return z.flatten(-2).abs().square().mean(-1).sqrt()


def with_dose(direction,received_rms,fraction):
    norm=packet_rms(direction)
    valid=norm>1e-7*received_rms.clamp_min(1e-8)
    scale=torch.where(valid,fraction*received_rms/norm.clamp_min(1e-12),0.)
    return direction*scale[...,None,None],valid


@torch.no_grad()
def predict(project,out,batch):
    side='lora'
    held=project/'runs'/SOURCE_PANEL/side/'held'
    ids,rx,day,_=previous.panel(project,side,'physical')
    fork=net.Fork(project,side)
    f=identity.reader(project,side)
    grid,t=load(project,FROZEN_DOSE,side,'dose_grid')
    gain,_=load(project,SOURCE_PANEL,side,'gain_project')
    budget,_=load(project,previous.FROZEN_BOUNDED,side,'budget_003')
    z=torch.randn(2,8192,device='cuda:0',dtype=torch.complex64)
    fork.smoke(z)
    if tuple(f(z).shape)!=(2,identity.CLASSES_PER_SIDE[side]):
        raise ValueError('No-query frozen-head smoke failed')
    print('COUNTERFACTUAL_NO_QUERY_SMOKE_PASS',flush=True)
    prediction,masks,doses,wave=[],[],[],[]
    canonical=bench.load_npz(held/'clean.npz')['raw']
    for scene in bench.SCENES:
        captured=bench.load_npz(held/f'{scene}.npz')
        if str(captured['side'])!=side or str(captured['scene'])!=scene or any(
                not np.array_equal(captured[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
            raise ValueError('Source-only paired panel and physical order differ')
        parts=[]
        for a in range(0,len(ids),batch):
            b=min(a+batch,len(ids))
            y=io.arr_tensor(captured['raw'][a:b],'cuda:0')
            x=io.arr_tensor(canonical[a:b],'cuda:0')
            features,base,proposal=net.geometry(fork(y))
            signed=net.signed_actions(proposal)
            d0=action(grid,features,net.candidate_actions(proposal,'dose'),'dose_grid',t)
            d1=action(gain,features,net.physical_actions(signed,y,base,'gain_project'),'gain_project',-float('inf'))
            d2=action(budget,features,net.budget_actions(signed,y,'budget_003'),'budget_003',-float('inf'))
            yrms=y.abs().square().mean(-1).sqrt()
            shared=((d0.abs().amax(-1)>0)&(d1.abs().amax(-1)>0)&(d2.abs().amax(-1)>0))[...,None]
            case=[with_dose(d*shared,yrms,v) for d in (d0,-d0,d1,d2) for v in DOSES]
            support=torch.stack([good for _,good in case]).all(0)
            edits=torch.stack((torch.zeros_like(base),d0,*(edit for edit,_ in case)))
            actual=packet_rms(edits)/yrms.clamp_min(1e-8)
            prescribed=actual.new_tensor(list(DOSES)*len(DIRECTIONS))[:,None]
            if bool(support.any()) and not torch.allclose(actual[2:,support],prescribed.expand(-1,int(support.sum())),
                                                          rtol=2e-5,atol=1e-7):
                raise ValueError('RMS intervention was not matched')
            if not bool(actual.isfinite().all()):
                raise ValueError('Nonfinite intervention')
            needed=net.aligned_reference(base,x)-base
            pr=(edits*needed.conj()).real.mean((-1,-2))
            den=needed.abs().square().mean((-1,-2))+.003*yrms.square()
            benefit=(2*pr-edits.abs().square().mean((-1,-2)))/den.clamp_min(1e-8)
            logits=torch.stack([f(w.flatten(-2)) for w in base+edits])
            if not bool(logits.isfinite().all()):
                raise ValueError('Malformed frozen-head predictions')
            parts.append((np.asarray(logits.argmax(-1).tolist(),np.int16),np.asarray(support.tolist()),
                          np.asarray(actual.tolist()),np.asarray(benefit.tolist())))
        p,m,d,u=(np.concatenate(v,axis=-1) for v in zip(*parts,strict=True))
        prediction.append(p);masks.append(m);doses.append(d);wave.append(u)
        print('COUNTERFACTUAL_PREDICTED',scene,len(ids),int(m.sum()),flush=True)
    bench.save_npz(out/'predictions.npz',ids=ids,rx=rx,day=day,scenes=bench.SCENES,modes=NAMES,
                   prediction=np.stack(prediction),common=np.stack(masks),rms=np.stack(doses),paired_gain=np.stack(wave))


def score(project,out):
    ids,rx,day,_=previous.panel(project,'lora','physical')
    p=bench.load_npz(out/'predictions.npz')
    if (p['prediction'].shape!=(7,len(NAMES),len(ids)) or tuple(p['modes'])!=NAMES or
        tuple(p['scenes'])!=bench.SCENES or any(not np.array_equal(p[k],v)
        for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Independent scoring needs the full frozen counterfactual matrix')
    truth=identity.source_truth(project,'lora',ids,rx)
    hit=p['prediction']==truth[None,None]
    common=p['common'][1:]
    if not common.any():
        raise ValueError('Empty common editing support')
    def ci(d):
        per=np.sum(d*common,axis=0)
        rng=np.random.default_rng(2026121111)
        index=[np.flatnonzero(rx==r) for r in np.unique(rx)]
        samples=np.concatenate([rng.choice(j,(2500,len(j))) for j in index],axis=-1)
        den=np.maximum(1,common.sum(0)[samples].sum(-1))
        return (100*np.quantile(per[samples].sum(-1)/den,[.025,.975])).tolist()
    anchor=hit[1:,0]
    out_rows={}
    for i,mode in enumerate(NAMES):
        c=hit[1:,i]
        effect=c.astype(int)-anchor
        out_rows[mode]=dict(correct=int((c&common).sum()),gained=int(((~anchor)&c&common).sum()),
                            lost=int((anchor&~c&common).sum()),ci95_pp=ci(effect),
                            mean_rms=float(p['rms'][1:,i][common].mean()),
                            paired_gain=float(p['paired_gain'][1:,i][common].mean()))
    by_name=lambda k:hit[1:,NAMES.index(k)]
    bad=(anchor&~by_name('grid_2')&common)
    lower=by_name('grid_0')
    fixed_direction=by_name('gain_2')
    outcomes=dict(anchor_losses=int(bad.sum()),dose_only=int((bad&lower&~fixed_direction).sum()),
                  direction_only=int((bad&~lower&fixed_direction).sum()),
                  both=int((bad&lower&fixed_direction).sum()),neither=int((bad&~lower&~fixed_direction).sum()),
                  joint_gain_small=int((bad&by_name('gain_0')).sum()),
                  reverse_same_dose=int((bad&by_name('reverse_grid_2')).sum()))
    contrasts={}
    for label,a,b in (('lower_dose_grid','grid_0','grid_2'),('gain_direction_high','gain_2','grid_2'),
                      ('gain_direction_low','gain_0','grid_0'),('reverse_direction_high','reverse_grid_2','grid_2'),
                      ('budget_direction_low','budget_0','grid_0')):
        d=by_name(a).astype(int)-by_name(b)
        contrasts[label]=dict(net=int(d[common].sum()),ci95_pp=ci(d))
    bench.write_json(out/'score.json',dict(side='lora',baseline='official_native_real_gain',n=len(ids),
                    common=int(common.sum()),common_per_scene=common.sum(1).tolist(),doses=DOSES,
                    outcomes=outcomes,comparisons=contrasts,results=out_rows))
    print('COUNTERFACTUAL_INDEPENDENT_TRUTH_LAST_COMPLETE',int(common.sum()),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--batch',type=int,default=28)
    a=p.parse_args()
    if a.stage=='predict':
        predict(a.project,a.root,a.batch)
    else:
        score(a.project,a.root)


if __name__=='__main__':
    main()
