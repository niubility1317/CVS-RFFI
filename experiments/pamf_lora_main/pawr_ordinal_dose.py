"""Refit PAWR-Net's ordinal dose on source U with bounded clean edits."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import packet_same_domain_dual as dual
from . import pawr_compression as compact
from . import pawr_action_students as action
from . import pawr_action_study as study


PARENT = '20261210-phase1-pawr-action-distill-lora-wisig-s2026121193-r01'
NAMES = ('native_baseline','pawr_net','previous_compact','uncalibrated_student','match_histogram','cap003')
SELECTED = {'wisig':'action_kd','lora':'shape_kd'}
STEPS = 800


def frozen_student(project, side):
    root = project/'runs'/PARENT/side
    k = SELECTED[side]
    state = compact.weights(root/'models'/f'{k}.pt', side, 'mode', k)
    model = action.Polisher(k).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['state'], strict=True)
    cutoff = torch.tensor(state['cutoff'], device='cuda:0')
    if cutoff.shape != (5,) or not bool(cutoff.isfinite().all()):
        raise ValueError('Parent dose threshold invalid')
    return model, cutoff


@torch.no_grad()
def cache(ref, model, bank, rows, batch):
    y, x, n = compact.training_signals(bank, rows)
    chunks = []
    for i in range(0,len(y),batch):
        raw = y[i:i+batch].cuda()
        ids = list(range(i,min(i+batch,len(y))))
        clean = torch.tensor(ids, device='cuda:0') < n
        mid, native, coord = ref.primary(raw)
        _, _, old = ref.correction(raw,mid,native,coord,True)
        base = action.block(native)
        d, valid, latent = model.direction(action.inputs(raw,mid,base),torch.zeros_like(base),raw,base)
        gain, safe = action.shape_score(base,d,x[[k % n for k in ids]].cuda(),raw,clean)
        feat = dual.ladder.tiled_evidence(d[:,None],base,raw)[:,0].mean(-1)
        slope = (d*base.conj()).real.mean((-2,-1))/dual.energy(raw).clamp_min(1e-8)
        f = torch.cat((latent.mean((1,3)),latent.amax((1,3)),feat,slope[:,None]),1)
        chunks.append((f,gain,safe&valid[:,None],clean,old))
    return tuple(torch.cat(x) for x in zip(*chunks,strict=True))


@torch.no_grad()
def calibrate(model, data, cap):
    f, _, safe, clean, old = data
    scores = .2 * model.evidence(f)
    keep = torch.ones_like(clean)
    clean_max = int(clean.sum()) // 25
    thresholds = []
    for i in range(5):
        score = scores[:,i]
        eligible = keep & safe[:,i]
        old_count = int(((old>=i+1)&~clean).sum())
        possible = score[eligible&~clean].sort(descending=True).values
        ceiling = score.max() + 1.
        if i >= cap or old_count == 0 or possible.numel() == 0:
            cutoff = ceiling
        elif old_count >= possible.numel():
            cutoff = possible[-1] - 1e-6
        else:
            cutoff = (possible[old_count-1] + possible[old_count]) * .5
        quiet = score[eligible&clean].sort(descending=True).values
        if i==0 and quiet.numel()>clean_max:
            cutoff = torch.maximum(cutoff, quiet[clean_max])
        thresholds.append(cutoff)
        keep = eligible & (score > cutoff)
    t = torch.stack(thresholds)
    amount, ordinal = dual.ladder.dose_selection(scores,safe,t)
    stops = torch.arange(1, 6, device=score.device)
    old_curve = ((old[~clean, None] >= stops)).sum(0).tolist()
    new_curve = ((ordinal[~clean, None] + 1 >= stops)).sum(0).tolist()
    return t, torch.bincount(ordinal+1,minlength=6).tolist(), int(((amount>0)&clean).sum()), old_curve, new_curve


def fit(project,side,out,batch):
    torch.manual_seed(study.SEED+14)
    teacher=action.References(project,side)
    m, t=frozen_student(project,side)
    with torch.no_grad():
        y=torch.randn(2,256 if side=='wisig' else 8192,device='cuda:0',dtype=torch.complex64)
        mid, b, _=teacher.primary(y)
        z=action.block(b)
        x,*_=action.dose(m,action.inputs(y,mid,z),torch.zeros_like(z),y,z,t)
        if not bool(x.isfinite().all()):
            raise ValueError('Real source-only dose parent smoke failed')
    print('PAWR_ORDINAL_SMOKE',side,flush=True)
    bank,fit_ids,cal=compact.source(project,side)
    f,w,safe,clean,old=cache(teacher,m,bank,fit_ids,batch)
    held=cache(teacher,m,bank,cal,batch)
    m.evidence.requires_grad_(True)
    params=list(m.evidence.parameters())
    opt=torch.optim.AdamW(params,lr=.00035,weight_decay=.001)
    i=old[:,None]>=torch.arange(1,6,device='cuda:0')
    target=torch.where(clean[:,None],0.,.83*i.float()+.17*(w>0).float())
    target=target*safe
    for step in range(1,STEPS+1):
        idx=torch.randint(len(f),(batch,),device='cuda:0')
        logits=m.evidence(f[idx])
        weight=(1.+clean[idx,None].float())*(1.+target[idx])
        loss=(F.binary_cross_entropy_with_logits(logits,target[idx],reduction='none')*weight).mean()
        n=dual.step_update(loss,opt,params)
        opt.step()
        if step in (1,400,STEPS):
            print('PAWR_ORDINAL_FIT',side,step,float(loss.detach()),float(n),flush=True)
    m.requires_grad_(False)
    cut={}
    for name,cap in (('match_histogram',5),('cap003',2)):
        value, hist, quiet, old_curve, new_curve=calibrate(m,held,cap)
        cut[name]=value.cpu().tolist()
        print('PAWR_ORDINAL_FROZEN',side,name,hist,'clean_edits',quiet,'old_disturbed',old_curve,'new_disturbed',new_curve,flush=True)
    compact.save(out/'ordinal.pt',dict(side=side,mode=SELECTED[side],state=m.state_dict(),cutoffs=cut,steps=STEPS))


def load(project,side,out):
    student,t=frozen_student(project,side)
    result=compact.weights(out/'ordinal.pt',side,'mode',SELECTED[side])
    revised=copy.deepcopy(student)
    revised.load_state_dict(result['state'],strict=True)
    for k,p in student.named_parameters():
        if not k.startswith('evidence.') and not torch.equal(p,dict(revised.named_parameters())[k]):
            raise ValueError('Dose calibration changed frozen direction weights')
    cuts=[torch.tensor(result['cutoffs'][k],device='cuda:0') for k in NAMES[-2:]]
    if any(c.shape!=(5,) or not bool(c.isfinite().all()) for c in cuts):
        raise ValueError('Ordinal cutoff invalid')
    return ((student,t), (revised,cuts[0]), (revised,cuts[1]))


def input_panel(project,side,which):
    parent=project/'runs'/PARENT/side
    path=parent/f'{which}-predictions.npz'
    r=dual.bench.load_npz(path)
    v=(r['ids'],r['rx'],r['day'])
    cols=(0,1,2,action.NAMES.index(SELECTED[side]))
    if str(r['side'])!=side or str(r['panel'])!=which or tuple(r['views'])!=dual.bench.SCENES:
        raise ValueError('The earlier source observation manifest is required')
    if which=='fresh':
        root=parent/'fresh'
        a=dual.bench.load_npz(root/'manifest.npz')
        chosen=(a['ids'],a['rx'],a['day'])
    else:
        root,*d,_=dual.retained_panel(project,side,int(which[-1]))
        chosen=tuple(d)
    if any(not np.array_equal(x,y) for x,y in zip(v,chosen,strict=True)):
        raise ValueError('Reused source observation manifest changed')
    return root,*v,r['predictions'][:,cols],r['dose'][:,cols[3]-1],r['dose'][:,1]


def infer(net,features,y,b,threshold,cap=False):
    prior=torch.zeros_like(b)
    if not cap:
        return action.dose(net,features,prior,y,b,threshold)
    direction,valid,latent=net.direction(features,prior,y,b)
    scores=net.estimate(latent,direction,b,y)
    feasible=dual.ladder.safe_grid(direction[:,None],b)[:,0]&valid[:,None]
    feasible[:,2:]=False
    amount,j=dual.ladder.dose_selection(scores,feasible,threshold)
    return (b+direction*amount[:,None,None]).flatten(-2),direction,j+1


@torch.no_grad()
def predict(project,side,out,batch,which):
    ref=action.References(project,side)
    states=load(project,side,out)
    reader=dual.identity.reader(project,side)
    root,ids,rx,day,old,prior_levels,_=input_panel(project,side,which)
    stored,levels=[],[]
    for i,scene in enumerate(dual.bench.SCENES):
        v=dual.bench.load_npz(root/f'{scene}.npz')
        if any(not np.array_equal(v[k],a) for k,a in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
            raise ValueError('Ordinal replay source changed')
        pred, idx=[],[]
        for start in range(0,len(ids),batch):
            y=dual.io.arr_tensor(v['raw'][start:start+batch],'cuda:0')
            mid,b,_=ref.primary(y)
            b=action.block(b)
            f=action.inputs(y,mid,b)
            results=[infer(net,f,y,b,t,i==2) for i,(net,t) in enumerate(states)]
            logits=[reader(z) for z,_,_ in results]
            if not all(s.shape==(len(y),dual.identity.CLASSES_PER_SIDE[side]) and bool(s.isfinite().all())
                       for s in logits):
                raise ValueError('Frozen ordinal policy produced invalid predictions')
            pred.append(np.asarray([s.argmax(1).tolist() for s in logits],dtype=np.int16))
            idx.append(np.asarray([k.tolist() for _,_,k in results],dtype=np.int8))
        a=np.concatenate(pred,axis=-1)
        q=np.concatenate(idx,axis=-1)
        if not np.array_equal(a[0],old[i,-1]) or not np.array_equal(q[0],prior_levels[i]):
            raise ValueError('Unmodified compact student dose or prediction failed exact replay')
        stored.append(np.concatenate((old[i],a[1:]),axis=0))
        levels.append(q)
        print('PAWR_ORDINAL_PREDICTED',side,which,scene,flush=True)
    dual.bench.save_npz(out/f'{which}.npz',side=side,which=which,modes=NAMES,
        ids=ids,rx=rx,day=day,views=dual.bench.SCENES,predictions=np.stack(stored),dose=np.stack(levels))
    print('PAWR_ORDINAL_FROZEN_PREDICTIONS',side,which,flush=True)


@torch.no_grad()
def repair(project,side,out,batch,which):
    """Replace only predictions that violated the source-independent hard cap."""
    prev=project/'runs'/'20261210-phase1-pawr-ordinal-dose-lora-wisig-s2026121207-r01'/side
    saved=dual.bench.load_npz(prev/f'{which}.npz')
    root,ids,rx,day,old,levels,_=input_panel(project,side,which)
    if (str(saved['side'])!=side or str(saved['which'])!=which or tuple(saved['modes'])!=NAMES or
            tuple(saved['views'])!=dual.bench.SCENES or
            not np.array_equal(saved['predictions'][:,:4],old) or not np.array_equal(saved['dose'][:,0],levels) or
            any(not np.array_equal(saved[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Repair input is not the original frozen source prediction')
    bad=saved['dose'][:,2]>2
    total=int(bad.sum())
    if total:
        ref=action.References(project,side)
        net, cut = load(project,side,out)[-1]
        reader=dual.identity.reader(project,side)
        for j in np.flatnonzero(bad.any(1)):
            raw=dual.bench.load_npz(root/f'{dual.bench.SCENES[j]}.npz')
            if any(not np.array_equal(raw[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
                raise ValueError('Repair sample manifest changed')
            violating=np.flatnonzero(bad[j])
            for start in np.unique((violating//batch)*batch):
                y=dual.io.arr_tensor(raw['raw'][start:start+batch],'cuda:0')
                mid,b,_=ref.primary(y)
                b=action.block(b)
                z,_,q=infer(net,action.inputs(y,mid,b),y,b,cut,True)
                logits=reader(z)
                if not bool(logits.isfinite().all()) or int(q.max())>2:
                    raise ValueError('Hard cap repair failed')
                ix=violating[(violating>=start)&(violating<start+len(y))]
                label=np.asarray(logits.argmax(1).tolist(),dtype=np.int16)
                ordinals=np.asarray(q.tolist(),dtype=np.int8)
                saved['predictions'][j,-1,ix]=label[ix-start]
                saved['dose'][j,2,ix]=ordinals[ix-start]
    if np.any(saved['dose'][:,2]>2):
        raise ValueError('Cap violations remain in repaired prediction')
    dual.bench.save_npz(out/f'{which}.npz',**saved)
    print('PAWR_ORDINAL_HARD_CAP_FROZEN',side,which,total,flush=True)


@torch.no_grad()
def timing(project, side, out):
    ref=action.References(project,side)
    states=load(project,side,out)
    bank,_,cal=compact.source(project,side)
    y=bank['left'][cal[:8].tolist()].cuda().split(1)
    timing=[[] for _ in states]
    for i in range(64):
        raw=y[i%len(y)]
        for j in (i%3,(i+1)%3,(i+2)%3):
            solver,cut=states[j]
            torch.cuda.synchronize()
            t=time.perf_counter_ns()
            mid,b,_=ref.primary(raw)
            b=action.block(b)
            infer(solver,action.inputs(raw,mid,b),raw,b,cut,j==2)
            torch.cuda.synchronize()
            if i>=16:
                timing[j].append((time.perf_counter_ns()-t)/1e6)
    dual.bench.write_json(out/'timing.json',dict(side=side,device=torch.cuda.get_device_name(0),
        rows={k:dict(parameters=ref.parameters_for('shape_kd',p[0]),p50_ms=float(np.median(q)),
        p95_ms=float(np.percentile(q,95))) for k,q,p in zip(NAMES[-3:],timing,states,strict=True)}))


def aggregate(actual,dose,rx,previous_dose):
    m=np.ones_like(actual[1:,0])
    report={}
    for i,k in enumerate(NAMES):
        a=actual[1:,i]
        report[k]=dict(correct=actual[:,i].sum(-1).tolist(),
            **{key:dual.packet.pair_summary(a,actual[1:,j],m,rx)
               for j,key in enumerate(('native','pawr','previous','student'))})
        if i>=3:
            report[k]['dose']=np.bincount(dose[1:,i-3].ravel(),minlength=6).tolist()
            report[k]['clean_dose']=np.bincount(dose[0,i-3],minlength=6).tolist()
    report['previous_compact']['dose']=np.bincount(previous_dose[1:].ravel(),minlength=6).tolist()
    report['previous_compact']['clean_dose']=np.bincount(previous_dose[0],minlength=6).tolist()
    return report


def score(project,side,out):
    data=[]
    for k in study.WINDOWS:
        _,ids,rx,day,old,levels,prev=input_panel(project,side,k)
        p=dual.bench.load_npz(out/f'{k}.npz')
        z,d=p['predictions'],p['dose']
        if (str(p['side'])!=side or str(p['which'])!=k or tuple(p['modes'])!=NAMES or
                tuple(p['views'])!=dual.bench.SCENES or z.shape!=(7,len(NAMES),len(ids)) or
                d.shape!=(7,3,len(ids)) or not np.array_equal(z[:,:4],old) or
                not np.array_equal(d[:,0],levels) or d[:,2].max()>2 or
                any(not np.array_equal(p[a],b) for a,b in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Complete matched panels must precede truth-last')
        data.append((ids,rx,z,d,prev))
    matches=[(z==dual.identity.source_truth(project,side,ids,rx)[None,None],d,rx,prev)
             for ids,rx,z,d,prev in data]
    fold=lambda w: aggregate(*(np.concatenate(s,axis=-1) for s in zip(*w,strict=True)))
    dual.bench.write_json(out/'combined.json',dict(side=side,prior1200=fold(matches[:2]),
        fresh600=fold(matches[2:]),results=fold(matches),panels=[fold([r]) for r in matches]))
    print('PAWR_ORDINAL_CPU_TRUTH_LAST',side,1800,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('fit','predict','repair','score','timing'))
    cli.add_argument('side',choices=('wisig','lora'))
    cli.add_argument('project',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--panel',choices=study.WINDOWS)
    cli.add_argument('--batch',type=int,default=32)
    a=cli.parse_args()
    if a.stage in ('predict','repair'):
        globals()[a.stage](a.project,a.side,a.out,a.batch,a.panel)
    elif a.stage=='fit':
        fit(a.project,a.side,a.out,a.batch)
    else:
        globals()[a.stage](a.project,a.side,a.out)


if __name__=='__main__':
    main()
