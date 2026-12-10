"""Confirm the same frozen pure-amplitude 0.3% edit on new source packets."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_counterfactual as cf
from . import packet_dose_ladder as ladder
from . import packet_iq_policy as earlier
from . import parallel_iq_direction as net
from . import parallel_iq_study as prev

MODES=('strong','pure_fixed','pure_fixed_veto')
SEEDS=(2026121141,2026121143)


def prepare(project,side,root,parent):
    panels=[prev.panel(project,side,k)[0] for k in prev.SEEDS]
    panels += [earlier.panel(project,side,k)[0] for k in (0,1)]
    panels += [ladder.selection(parent/side/f'panel{k}',side,k)[0] for k in (0,1)]
    exclude=np.concatenate(panels)
    for k,seed in enumerate(SEEDS):
        ids,rx,day=prev.old.panel(project,side,seed=seed,exclude=exclude)
        exclude=np.concatenate((exclude,ids))
        out=root/f'panel{k}'
        bench.save_npz(out/'source_selection.npz',side=side,panel=k,ids=ids,rx=rx,day=day)
        prev.old.prepare(project,side,out,selection=(ids,rx,day))
        print('ANCHOR_CONFIRM_PREPARED',side,k,len(ids),flush=True)


@torch.no_grad()
def predict(project,side,out,models,batch,which):
    ids,rx,day=ladder.selection(out,side,which)
    fork=net.Fork(project,side)
    teacher=identity.reader(project,side)
    gain,_=cf.load(project,cf.SOURCE_PANEL,side,'gain_project')
    head,threshold=ladder.load_head(models,side,'marginal_shape')
    probe=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
    fork.smoke(probe)
    if teacher(probe).shape!=(2,identity.CLASSES_PER_SIDE[side]):
        raise ValueError('Native source recognizer mismatch')
    print('ANCHOR_CONFIRM_REAL_CHECKPOINT_SMOKE_PASS',side,which,flush=True)
    panels=[]
    for scene in bench.SCENES:
        q=bench.load_npz(out/f'{scene}.npz')
        if str(q['side'])!=side or str(q['scene'])!=scene or any(
            not np.array_equal(q[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
            raise ValueError('Registered physical observations do not align')
        parts=[]
        for start in range(0,len(ids),batch):
            y=io.arr_tensor(q['raw'][start:start+batch],'cuda:0')
            features,base,p,_,pure,eligible,evidence=ladder.observe(fork,gain,y)
            bank,safe,_=ladder.common_directions(pure,p,base,y)
            support=safe[:,0,1]
            estimates=head(features,evidence)
            if not bool(estimates.isfinite().all()):
                raise ValueError('Invalid frozen marginal decision')
            dose,_=ladder.dose_selection(estimates,eligible,threshold)
            gate=support&(dose>0)
            edit=bank[:,0]*(.003*support[:,None,None])
            ladder.equal_dose((edit,),torch.full_like(dose,.003),y,support)
            f=teacher(base.flatten(-2))
            if not bool(f.isfinite().all()):
                raise ValueError('Invalid frozen baseline')
            direct=f.argmax(1)
            full=direct.clone()
            if bool(support.any()):
                gain_logits=teacher((base[support]+edit[support]).flatten(-2))
                if not bool(gain_logits.isfinite().all()):
                    raise ValueError('Invalid fixed pure-amplitude logits')
                full[support]=gain_logits.argmax(1)
            kept=torch.where(gate,full,direct)
            parts.append((np.asarray(torch.stack((direct,full,kept)).tolist(),np.int16),
                          np.asarray(support.tolist(),bool),np.asarray(gate.tolist(),bool)))
        x,s,g=(np.concatenate(z,axis=-1) for z in zip(*parts,strict=True))
        panels.append((x,s,g))
        print('ANCHOR_CONFIRM_PREDICTED',side,which,scene,len(ids),int(g.sum()),flush=True)
    x,s,g=(np.stack(z) for z in zip(*panels,strict=True))
    bench.save_npz(out/'predictions.npz',side=side,panel=which,ids=ids,rx=rx,day=day,modes=MODES,views=bench.SCENES,
                   predictions=x,full_support=s,veto_support=g)
    print('ANCHOR_CONFIRM_PREDICTIONS_FROZEN',side,which,flush=True)


def score(project,side,root):
    rows=[]
    for k in (0,1):
        out=root/f'panel{k}'
        ids,rx,day=ladder.selection(out,side,k)
        p=bench.load_npz(out/'predictions.npz')
        x=p['predictions']
        if (tuple(p['modes'])!=MODES or tuple(p['views'])!=bench.SCENES or str(p['side'])!=side or int(p['panel'])!=k
            or x.shape!=(7,3,len(ids)) or x.min()<0 or x.max()>=identity.CLASSES_PER_SIDE[side]
            or any(p[j].shape!=(7,len(ids)) or p[j].dtype.kind!='b' for j in ('full_support','veto_support'))
            or (p['veto_support']&~p['full_support']).any()
            or any(not np.array_equal(p[j],a) for j,a in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Both native frozen source matrices are required')
        rows.append((ids,rx,p))
    if np.intersect1d(rows[0][0],rows[1][0]).size:
        raise ValueError('Confirmation panels overlap')
    results=[]
    correct=[p['predictions']==identity.source_truth(project,side,ids,rx)[None,None] for ids,rx,p in rows]
    coverage=[np.stack((p['full_support'],p['veto_support'])) for _,_,p in rows]
    samples=(*zip(correct,coverage,[r[1] for r in rows],strict=True),
             (np.concatenate(correct,axis=-1),np.concatenate(coverage,axis=-1),np.concatenate([r[1] for r in rows])))
    for c,cover,rx in samples:
        reference=c[1:,0]
        by_row={}
        for j,m in enumerate(MODES[1:]):
            comparison=earlier.pair_summary(c[1:,j+1],reference,np.ones_like(reference),rx)
            by_row[m]=dict(practical=comparison,clean_net=int(c[0,j+1].sum()-c[0,0].sum()),
                           coverage=int(cover[j,1:].sum()),correct=c[:,j+1].sum(-1).tolist())
        results.append(by_row)
    name='pure_fixed_veto'
    stable=(all(p[name]['practical']['net']>0 and p[name]['clean_net']>=0 for p in results[:2])
            and results[2][name]['practical']['ci95_pp'][0]>0)
    bench.write_json(root/'confirmation.json',dict(side=side,baseline=earlier.BASELINES[side],baseline_correct=samples[2][0][:,0].sum(-1).tolist(),
                    panels=results[:2],combined=results[2],prespecified=name,stable=bool(stable)))
    print('ANCHOR_CONFIRM_SOURCE_TRUTH_LAST_COMPLETE',side,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','predict','score'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--parent',type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--panel',type=int,choices=(0,1),default=0)
    p.add_argument('--batch',type=int,default=28)
    a=p.parse_args()
    if a.stage=='prepare':
        prepare(a.project,a.side,a.root,a.parent)
    elif a.stage=='predict':
        predict(a.project,a.side,a.root,a.models,a.batch,a.panel)
    else:
        score(a.project,a.side,a.root)


if __name__=='__main__':
    main()
