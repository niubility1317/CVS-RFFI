"""Independent packet dose ladders and exactly matched direction tests."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_counterfactual as cf
from . import packet_iq_policy as earlier
from . import parallel_iq_direction as net
from . import parallel_iq_study as prev


MODES=('marginal_mean','marginal_lower','marginal_shape')
DIR_MODES=('amplitude','complex')
DOSES=(.0015,.003,.006,.009,.012)
SOURCE_SEEDS=(2026121133,2026121137)
TRAIN_SEED=2026121131
NAMES=('strong','frozen_gain','pure_fixed','amplitude_fixed','complex_fixed',
       *(f'{m}_{k}' for m in MODES for k in ('pure','matched_pure','amplitude','complex')))


def prepare(project,side,root):
    excluded=np.concatenate([prev.panel(project,side,p)[0] for p in prev.SEEDS]+
                            [earlier.panel(project,side,k)[0] for k in (0,1)])
    for k,seed in enumerate(SOURCE_SEEDS):
        out=root/f'panel{k}'
        ids,rx,day=prev.old.panel(project,side,seed=seed,exclude=excluded)
        excluded=np.concatenate((excluded,ids))
        bench.save_npz(out/'source_selection.npz',ids=ids,rx=rx,day=day,side=side,panel=k)
        prev.old.prepare(project,side,out,selection=(ids,rx,day))
        print('LADDER_PANEL_PREPARED',side,k,len(ids),flush=True)


def selection(out,side,k):
    p=bench.load_npz(out/'source_selection.npz')
    ids,rx,day=(p[x] for x in ('ids','rx','day'))
    if str(p['side'])!=side or int(p['panel'])!=k or len(ids)!=600 or len(np.unique(ids))!=600:
        raise ValueError('Unexpected registered physical source panel')
    return ids,rx,day


def ladder_tensors(reference):
    grid=reference.new_tensor(DOSES)
    return grid,torch.diff(grid,prepend=grid.new_zeros(1))


def packet_unit(x,y):
    rms=y.abs().square().mean(-1).sqrt()
    dim=(slice(None),)+(None,)*(x.ndim-3)
    return earlier.units(x,rms[dim])


def safe_grid(directions,base):
    # A strict bound relative to the current IQ prevents crossing through zero.
    cap=.3*base.abs()[:,None]
    relative=(directions.abs()/cap.clamp_min(1e-12)).amax((-1,-2))
    grid,_=ladder_tensors(relative)
    return relative[...,None]*grid<=1.


def tiled_evidence(directions,base,y):
    raw=net.block(y,base.shape[-1])[:,None]
    scale=y.abs().square().mean(-1).clamp_min(1e-8)[:,None,None]
    projection=directions*base[:,None].conj()
    return torch.stack(((directions.abs().square().mean(-1)/scale).clamp_min(1e-8).log().clamp(-15,8)*.2,
                        (projection.real.mean(-1)/scale).clamp(-4,4),
                        (projection.imag.mean(-1)/scale).clamp(-4,4),
                        ((directions*raw.conj()).real.mean(-1)/scale).clamp(-4,4)),2)


def observe(fork,gain,y):
    feat,base,p=net.geometry(fork(y))
    signed=net.signed_actions(p)
    projected=net.physical_actions(signed,y,base,'gain_project')
    edit=cf.action(gain,feat,projected,'gain_project',-float('inf'))
    direction,valid=packet_unit(edit,y)
    safe=safe_grid(direction[:,None],base)[:,0]&valid[:,None]
    evidence=tiled_evidence(direction[:,None],base,y)[:,0]
    return feat,base,p,edit,direction,safe,evidence


def common_directions(pure,proposal,base,y):
    others,viable=earlier.direction_bank(base,proposal,y)
    window=(pure.abs().amax(-1)>0)&((others.abs().amax(-1)>0)|~viable[...,None]).all(1)
    raw=torch.cat((pure[:,None],others),1)*window[:,None,:,None]
    unit,valid=packet_unit(raw,y)
    feasible=safe_grid(unit,base)&valid[...,None]
    return unit,feasible,tiled_evidence(unit,base,y)


class DoseNet(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.features=nn.Sequential(nn.Conv1d(16,40,5,padding=2),nn.SiLU(),
                                    nn.Conv1d(40,40,3,padding=1),nn.SiLU())
        self.attention=nn.Conv1d(40,1,1)
        self.head=nn.Sequential(nn.Linear(80,40),nn.SiLU(),
                                nn.Linear(40,2 if mode=='marginal_shape' else len(DOSES)))

    def forward(self,features,amplitude):
        token=self.features(torch.cat((features,amplitude),1))
        pooled=(self.attention(token).softmax(-1)*token).sum(-1)
        out=self.head(torch.cat((pooled,token.mean(-1)),1))
        if self.mode!='marginal_shape':
            return .2*out
        grid,_=ladder_tensors(out)
        ends=grid+torch.cat((grid.new_zeros(1),grid[:-1]))
        return .3*out[:,:1].tanh()-(.5+F.softplus(out[:,1:2]))*ends


class DirectionNet(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.encoder=nn.Sequential(nn.Conv1d(12,32,5,padding=2),nn.SiLU(),nn.Conv1d(32,32,3,padding=1))
        self.tokens=nn.Sequential(nn.Linear(36,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.attention=nn.Linear(32,1)
        self.head=nn.Sequential(nn.Linear(65,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,features,evidence,doses):
        x=self.encoder(features).transpose(1,2)[:,None].expand(-1,evidence.shape[1],-1,-1)
        token=self.tokens(torch.cat((x,evidence.transpose(-1,-2)),-1))
        mean=token.mean(-2)
        focus=(self.attention(token).softmax(-2)*token).sum(-2) if self.mode=='complex' else token.amax(-2)
        summary=torch.cat((mean,focus),-1)[:,:,None].expand(-1,-1,len(doses),-1)
        condition=(doses/.012)[None,None,:,None].expand(*summary.shape[:3],1)
        score=.2*self.head(torch.cat((summary,condition),-1)).squeeze(-1)
        return score-score[:,:1]


def dose_value(base,unit,reference,level,shape):
    grid,_=ladder_tensors(base.real)
    projection=(unit*(reference-base)[:,None].conj()).real.mean((-1,-2))/level[:,None]
    value=2*projection[...,None]*grid-grid.square()
    if shape:
        edits=unit[:,:,None]*grid[None,None,:,None,None]
        worsening=net.shape_worsening(base[:,None,None],edits,reference[:,None,None],
                                       level[:,None,None,None,None]).mean(-1)
        value=value-.4*worsening
    return value


def marginal(curve,clean):
    grid,steps=ladder_tensors(curve)
    curve=torch.where(clean[:,None],-5*grid.square(),curve)
    return torch.diff(curve,dim=1,prepend=curve.new_zeros(len(curve),1))/steps


def dose_selection(score,valid,threshold):
    # Starting below the 0.3% anchor allows reduction or rejection. Each higher
    # dose needs its own positive increment and all preceding steps.
    grid,_=ladder_tensors(score)
    qualified=(score>threshold)&valid
    accepted=qualified.to(torch.int32).cumprod(1).sum(1)
    dose=torch.cat((grid.new_zeros(1),grid))[accepted]
    return dose,accepted-1


def direction_decision(score,valid,dose_index,mode,threshold):
    index=dose_index.clamp_min(0)
    scalar=score.gather(2,index[:,None,None].expand(-1,score.shape[1],1)).squeeze(-1)
    ok=valid.gather(2,index[:,None,None].expand_as(valid[:,:,:1])).squeeze(-1)
    if mode=='amplitude':
        ok[:,1:5]=False
    shared=ok[:,0]&(dose_index>=0)
    scalar=scalar.masked_fill(~ok,-float('inf'))
    top,choice=scalar.max(1)
    return torch.where(shared&(top>threshold),choice,0),shared


@torch.no_grad()
def make_cache(fork,gain,bank,rows,batch):
    ids=rows.tolist()
    x=bank['clean'][ids].cuda()
    y=torch.cat((x,bank['left'][ids].cuda(),bank['right'][ids].cuda()))
    clean=(torch.arange(len(y),device=y.device)<len(x))
    parts=[]
    for y0,x0,c0 in zip(y.split(batch),x.repeat(3,1).split(batch),clean.split(batch),strict=True):
        f,b,p,_,unit,safe,amp=observe(fork,gain,y0)
        level=y0.abs().square().mean(-1).clamp_min(1e-8)
        reference=net.aligned_reference(b,x0)
        a=dose_value(b,unit[:,None],reference,level,False)[:,0]
        s=dose_value(b,unit[:,None],reference,level,True)[:,0]
        bank_dir,valid,info=common_directions(unit,p,b,y0)
        gain_dir=dose_value(b,bank_dir,reference,level,False)
        shape_dir=dose_value(b,bank_dir,reference,level,True)
        grid,_=ladder_tensors(a)
        gain_dir=(gain_dir-gain_dir[:,:1])/grid
        shape_dir=(shape_dir-shape_dir[:,:1])/grid
        parts.append((f,amp,safe,a,s,c0,info,valid,gain_dir,shape_dir))
    return tuple(torch.cat(z) for z in zip(*parts,strict=True))


def slice_cache(data,indices):
    return tuple(x[indices] for x in data)


@torch.no_grad()
def dose_check(head,data,mode):
    feat,amp,safe,value,shape,clean=data[:6]
    if mode=='marginal_shape':
        value=shape
    estimates=head(feat,amp)
    actual=marginal(value,clean)
    guards=[]
    grid,_=ladder_tensors(estimates)
    upper={'marginal_mean':(0,0,0,0,0),
           'marginal_lower':(0,0,.55,.70,.85),
           'marginal_shape':(0,0,.60,.75,.90)}[mode]
    for i in range(len(DOSES)):
        score=estimates[:,i]
        floor=.003 if i<2 else (.008+.005*(i-2))
        negative=(actual[:,i]<=0)&safe[:,i]&~clean
        risk=score[negative]
        if risk.numel()>=12:
            floor=max(floor,float(torch.quantile(risk,.9)))
        if i<2 and bool((clean&safe[:,i]).any()):
            floor=max(floor,float(torch.quantile(score[clean&safe[:,i]],.99,interpolation='higher')))
        practical=safe[:,i]&~clean
        if upper[i] and bool(practical.any()):
            floor=max(floor,float(torch.quantile(score[practical],upper[i])))
        guards.append(floor)
    threshold=estimates.new_tensor(guards)
    dose,idx=dose_selection(estimates,safe,threshold)
    held=value.gather(1,idx.clamp_min(0)[:,None]).squeeze(1)
    held=torch.where(dose>0,held,0.)
    cost=torch.where(clean,5*dose.square(),-held+1.5*F.relu(-held)).mean()
    return float(cost),threshold.tolist(),torch.bincount(idx+1,minlength=len(grid)+1).tolist()


def dose_loss(head,data,mode):
    feat,amp,safe,value,shape,clean=data[:6]
    target=marginal(shape if mode=='marginal_shape' else value,clean).clamp(-1.5,1.5)
    error=(target-head(feat,amp))/.10
    if mode=='marginal_lower':
        terms=torch.maximum(.25*error,-.75*error)
    else:
        terms=F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none')+.10*F.relu(-error)
    return (terms*safe).sum()/safe.sum().clamp_min(1)


def direction_loss(head,data,mode):
    feat,_,_,_,_,clean,evidence,feasible,amp_value,shape_value=data
    target=(amp_value if mode=='amplitude' else shape_value).clamp(-1.5,1.5)
    grid,_=ladder_tensors(feat)
    get=head(feat,evidence,grid)
    valid=feasible.clone()
    if mode=='amplitude':
        valid[:,1:5]=False
    valid=valid&valid[:,:1]
    target[:,1:]=torch.where(clean[:,None,None],-.04,target[:,1:])
    err=(get-target)/.10
    fit=F.smooth_l1_loss(err,torch.zeros_like(err),reduction='none')+.2*F.relu(err)
    logits=(get/.04).masked_fill(~valid,-1e4)
    teacher=(target/.04).masked_fill(~valid,-1e4).softmax(1)
    rank=-(teacher*logits.log_softmax(1)).sum(1)
    return (fit*valid).sum()/valid.sum().clamp_min(1)+.25*(rank*valid[:,0]).sum()/valid[:,0].sum().clamp_min(1)


@torch.no_grad()
def direction_check(head,data,mode):
    feat,_,_,_,_,clean,evidence,valid,amp_value,shape_value=data
    actual=amp_value if mode=='amplitude' else shape_value
    grid,_=ladder_tensors(feat)
    score=head(feat,evidence,grid)
    valid=valid.clone()
    if mode=='amplitude':
        valid[:,1:5]=False
    valid=valid&valid[:,:1]
    options=[]
    r=torch.arange(len(feat),device=feat.device)
    ranked_score,ranked_idx=score.masked_fill(~valid,-float('inf')).max(1)
    for threshold in (.003,.008,.015,.03,.06,.10):
        use=ranked_score>threshold
        picked=torch.where(use,ranked_idx,0)
        utility=actual[r[:,None],picked,torch.arange(len(grid),device=feat.device)[None]]
        penalty=torch.where(clean[:,None],.04*(picked!=0),-utility+1.5*F.relu(-utility))
        objective=(penalty*valid[:,0]).sum()/valid[:,0].sum().clamp_min(1)
        options.append((float(objective),-threshold,int((picked!=0).sum())))
    cost,neg,changed=min(options)
    return cost,-neg,changed


def fit(project,side,out,steps,batch):
    fork=net.Fork(project,side)
    gain,_=cf.load(project,cf.SOURCE_PANEL,side,'gain_project')
    path=project/'runs'/prev.old.U_RUN[side]/'legal-source-pairs.pt'
    bank=torch.load(str(path),map_location='cpu',mmap=True,weights_only=True)
    rows=bank['source_group_rows']
    groups=np.asarray(rows.tolist() if torch.is_tensor(rows) else rows)
    train,val=prev.partitions(groups,side)
    if len(set(bank['physical_u_rows']))!=len(groups):
        raise ValueError('Nonunique source U physical identities')
    real=bank['left'][val[:2].tolist()].cuda()
    fork.smoke(real)
    probe=observe(fork,gain,real)
    if not bool(probe[4].isfinite().all()):
        raise ValueError('Wrong real fixed amplitude checkpoint')
    print('LADDER_REAL_AMPLITUDE_SMOKE_PASS',side,flush=True)
    fit_data=make_cache(fork,gain,bank,train,batch)
    validation=make_cache(fork,gain,bank,val,batch)
    del fork,gain,bank
    for i,mode in enumerate((*MODES,*DIR_MODES)):
        is_dose=mode in MODES
        torch.manual_seed(TRAIN_SEED+i)
        head=(DoseNet(mode) if is_dose else DirectionNet(mode)).cuda()
        objective=dose_loss if is_dose else direction_loss
        validate=dose_check if is_dose else direction_check
        opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.002)
        lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
        best=float('inf')
        for step in range(1,steps+1):
            ix=torch.randint(len(fit_data[0]),(batch,),device='cuda:0')
            loss=objective(head,slice_cache(fit_data,ix),mode)
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
            opt.step()
            lr.step()
            if step==1 or step%160==0 or step==steps:
                cost,threshold,usage=validate(head,validation,mode)
                if cost<best:
                    best=cost
                    fixed=dict(side=side,mode=mode,seed=TRAIN_SEED+i,step=step,steps=steps,
                               threshold=threshold,source_validation_usage=usage,
                               state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
                print('LADDER_FIT',side,mode,step,float(loss),cost,flush=True)
        with (out/f'{mode}.pt').open('xb') as o:
            torch.save(fixed,o)
        print('LADDER_FROZEN',side,mode,fixed['step'],fixed['source_validation_usage'],flush=True)


def load_head(root,side,mode):
    fixed=torch.load(root/f'{mode}.pt',map_location='cpu',weights_only=True)
    if (fixed['side'],fixed['mode'])!=(side,mode):
        raise ValueError('Wrong native source checkpoint')
    head=(DoseNet(mode) if mode in MODES else DirectionNet(mode)).cuda().eval().requires_grad_(False)
    head.load_state_dict(fixed['state'],strict=True)
    threshold=torch.as_tensor(fixed['threshold'],device='cuda:0',dtype=torch.float32)
    if not bool(threshold.isfinite().all()):
        raise ValueError('Invalid source calibration threshold')
    return head,threshold


def matched_edits(score,bank,valid,dose,idx,heads):
    rows=torch.arange(len(dose),device=dose.device)
    pos=idx.clamp_min(0)
    shared=valid[rows,0,pos]&(dose>0)
    pure=bank[:,0]*dose[:,None,None]*shared[:,None,None]
    choice=[]
    for mode in DIR_MODES:
        pick,ok=direction_decision(score[mode],valid,idx,mode,heads[mode][1])
        if not torch.equal(ok,shared):
            raise ValueError('Mismatched native editing coverage')
        choice.append(pick)
    edits=[bank[rows,k]*dose[:,None,None]*shared[:,None,None] for k in choice]
    return (pure,*edits),shared,tuple(k!=0 for k in choice)


def equal_dose(matched,dose,y,support):
    if not bool(support.any()):
        return
    norms=torch.stack([earlier.power(z[support]).sqrt() for z in matched])
    actual=norms/y[support].abs().square().mean(-1).sqrt()
    if not torch.allclose(actual,dose[support][None].expand_as(actual),rtol=2e-5,atol=1e-7):
        raise ValueError('Direction comparison lost exact packet RMS')


@torch.no_grad()
def predict(project,side,out,models,batch,which):
    ids,rx,day=selection(out,side,which)
    fork=net.Fork(project,side)
    teacher=identity.reader(project,side)
    gain,old_threshold=cf.load(project,cf.SOURCE_PANEL,side,'gain_project')
    heads={m:load_head(models,side,m) for m in (*MODES,*DIR_MODES)}
    test=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
    fork.smoke(test)
    smoke=teacher(test)
    if smoke.shape!=(2,identity.CLASSES_PER_SIDE[side]) or not bool(smoke.isfinite().all()):
        raise ValueError('Wrong frozen native recognizer')
    print('LADDER_FROZEN_HEAD_SMOKE_PASS',side,which,flush=True)
    matrix=[]
    for scene in bench.SCENES:
        a=bench.load_npz(out/f'{scene}.npz')
        if str(a['side'])!=side or str(a['scene'])!=scene or any(
            not np.array_equal(a[key],v) for key,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
            raise ValueError('Source panel differs from registered physical order')
        chunks=[]
        for start in range(0,len(ids),batch):
            y=io.arr_tensor(a['raw'][start:start+batch],'cuda:0')
            feat,base,p,old,direction,safe,info=observe(fork,gain,y)
            signed=net.signed_actions(p)
            old_gate=cf.action(gain,feat,net.physical_actions(signed,y,base,'gain_project'),
                               'gain_project',old_threshold)
            bank,valid,tokens=common_directions(direction,p,base,y)
            grid,_=ladder_tensors(feat)
            scores={m:heads[m][0](feat,tokens,grid) for m in DIR_MODES}
            if not all(bool(z.isfinite().all()) for z in scores.values()):
                raise ValueError('Nonfinite direction scores')
            fixed=feat.new_full((len(y),),.003)
            idx=torch.ones(len(y),dtype=torch.long,device=y.device)
            edits0,shared0,changes0=matched_edits(scores,bank,valid,fixed,idx,heads)
            equal_dose(edits0,fixed,y,shared0)
            edits=[torch.zeros_like(base),old_gate,*edits0]
            shared_masks=[shared0]
            changes=[torch.stack(changes0)]
            dose_assign=[]
            for mode in MODES:
                model,threshold=heads[mode]
                estimate=model(feat,info)
                if not bool(estimate.isfinite().all()):
                    raise ValueError('Nonfinite dose predictions')
                dose,idx=dose_selection(estimate,safe,threshold)
                applied=direction*dose[:,None,None]
                match,mask,changed=matched_edits(scores,bank,valid,dose,idx,heads)
                equal_dose(match,dose,y,mask)
                edits.extend((applied,*(torch.where(mask[:,None,None],edit,applied) for edit in match)))
                shared_masks.append(mask)
                changes.append(torch.stack(changed))
                dose_assign.append(idx+1)

            original=teacher(base.flatten(-2))
            if not bool(original.isfinite().all()):
                raise ValueError('Bad reference logits')
            original=original.argmax(1)
            preds=[]
            for edit in edits:
                act=(edit!=0).flatten(-2).any(-1)
                out_label=original.clone()
                if bool(act.any()):
                    logits=teacher((base[act]+edit[act]).flatten(-2))
                    if not bool(logits.isfinite().all()):
                        raise ValueError('Bad intervention logits')
                    out_label[act]=logits.argmax(1)
                preds.append(out_label)
            chunks.append((np.asarray(torch.stack(preds).tolist(),np.int16),
                           np.asarray(torch.stack(shared_masks).tolist(),dtype=bool),
                           np.asarray(torch.stack(changes).tolist(),dtype=bool),
                           np.asarray(torch.stack(dose_assign).tolist(),np.int8)))
        p,h,c,d=(np.concatenate(v,axis=-1) for v in zip(*chunks,strict=True))
        matrix.append((p,h,c,d))
        print('LADDER_PREDICTED',side,which,scene,len(ids),h.sum(1).tolist(),flush=True)
    p,h,c,d=(np.stack(x) for x in zip(*matrix,strict=True))
    bench.save_npz(out/'predictions.npz',side=side,panel=which,ids=ids,rx=rx,day=day,views=bench.SCENES,
                   modes=NAMES,predictions=p,matched=h,changed=c,dose_bin=d)


def frozen(side,out,which):
    ids,rx,day=selection(out,side,which)
    z=bench.load_npz(out/'predictions.npz')
    p=z['predictions']
    if (p.shape!=(7,len(NAMES),len(ids)) or p.min()<0 or p.max()>=identity.CLASSES_PER_SIDE[side]
        or str(z['side'])!=side or int(z['panel'])!=which or tuple(z['modes'])!=NAMES or tuple(z['views'])!=bench.SCENES
        or z['matched'].shape!=(7,len(MODES)+1,len(ids)) or z['changed'].shape!=(7,len(MODES)+1,len(DIR_MODES),len(ids))
        or z['dose_bin'].shape!=(7,len(MODES),len(ids)) or not np.isin(z['dose_bin'],np.arange(len(DOSES)+1)).all()
        or any(not np.array_equal(z[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Complete frozen source evaluation required')
    return ids,rx,z


def summarize(correct,matched,changed,binning,rx):
    pos={mode:i for i,mode in enumerate(NAMES)}
    strong=correct[:,0]
    all_views=np.ones_like(strong[1:])
    pair=earlier.pair_summary
    rows={}
    for i,mode in enumerate(NAMES):
        rows[mode]=dict(correct=correct[:,i].sum(-1).tolist(),
                        practical=pair(correct[1:,i],strong[1:],all_views,rx))
    fixed={}
    for i,f in enumerate(DIR_MODES):
        h=matched[1:,0]
        fixed[f]=pair(correct[1:,pos[f+'_fixed']],correct[1:,pos['pure_fixed']],h,rx)
        fixed[f]['direction_changes']=int((changed[1:,0,i]&h).sum())
    group={}
    for i,m in enumerate(MODES):
        h=matched[1:,i+1]
        group[m]=dict(dose_counts=np.bincount(binning[1:,i].flatten(),minlength=len(DOSES)+1).tolist(),
                      clean_dose_counts=np.bincount(binning[0,i],minlength=len(DOSES)+1).tolist())
        for j,f in enumerate(DIR_MODES):
            d=pair(correct[1:,pos[m+'_'+f]],correct[1:,pos[m+'_matched_pure']],h,rx)
            d['direction_changes']=int((changed[1:,i+1,j]&h).sum())
            group[m][f]=d
    return dict(baseline_correct=strong.sum(-1).tolist(),rows=rows,fixed_direction=fixed,dose_ladder=group)


def score(project,side,out,which):
    ids,rx,p=frozen(side,out,which)
    truth=identity.source_truth(project,side,ids,rx)
    a=summarize(p['predictions']==truth[None,None],p['matched'],p['changed'],p['dose_bin'],rx)
    bench.write_json(out/'score.json',dict(side=side,baseline=earlier.BASELINES[side],panel=which,n=len(ids),
                    doses=(0,*DOSES),**a))
    print('LADDER_SOURCE_TRUTH_LAST_COMPLETE',side,which,len(ids),flush=True)


def combine(project,side,root):
    out=[root/f'panel{k}' for k in (0,1)]
    base=[frozen(side,x,k) for k,x in enumerate(out)]
    reports=[json.loads((x/'score.json').read_text(encoding='utf8')) for x in out]
    if np.intersect1d(base[0][0],base[1][0]).size or any(
        z['side']!=side or z['panel']!=k for k,z in enumerate(reports)):
        raise ValueError('Source confirmation panel overlap or identity mismatch')
    labels=np.concatenate([identity.source_truth(project,side,ids,rx) for ids,rx,_ in base])
    rx=np.concatenate([r for _,r,_ in base])
    def join(key):
        return np.concatenate([d[key] for _,_,d in base],axis=-1)
    result=summarize(join('predictions')==labels[None,None],join('matched'),join('changed'),join('dose_bin'),rx)
    verdict={}
    for m in MODES:
        for f in ('pure',*DIR_MODES):
            label=m+'_'+f
            primary=result['rows'][label]['practical']
            by_panel=[a['rows'][label]['practical']['net'] for a in reports]
            clean=[a['rows'][label]['correct'][0]-a['baseline_correct'][0] for a in reports]
            stable=all(d>0 for d in by_panel) and all(d>=0 for d in clean) and primary['ci95_pp'][0]>0
            direction_net=None
            if f!='pure':
                match=result['dose_ladder'][m][f]
                direction_net=[a['dose_ladder'][m][f]['net'] for a in reports]
                stable=stable and all(d>0 for d in direction_net) and bool(match['ci95_pp']) and match['ci95_pp'][0]>0
            verdict[label]=dict(stable=bool(stable),panel_net=by_panel,clean_net=clean,direction_panel_net=direction_net)
    bench.write_json(root/'combined.json',dict(side=side,baseline=earlier.BASELINES[side],n=len(labels),
                    doses=(0,*DOSES),qualification=verdict,**result))
    print('LADDER_INDEPENDENT_CONFIRMATION_COMPLETE',side,len(labels),flush=True)



def audit_anchor(project,side,root):
    fields=[]
    for k in (0,1):
        out=root/f'panel{k}'
        ids,rx,z=frozen(side,out,k)
        if not (out/'score.json').is_file():
            raise ValueError('Anchor audit uses fully completed independent source evaluations')
        correct=z['predictions']==identity.source_truth(project,side,ids,rx)[None,None]
        fields.append((rx,correct,z['matched'],z['dose_bin']))
    rx=np.concatenate([p[0] for p in fields])
    aggregate=[]
    cases=(*fields,(rx,*(np.concatenate([p[i] for p in fields],axis=-1) for i in (1,2,3))))
    for rx,correct,matched,binning in cases:
        reference=correct[1:,NAMES.index('pure_fixed')]
        report={}
        for i,m in enumerate(MODES):
            observed=correct[1:,NAMES.index(m+'_matched_pure')]
            support=matched[1:,0]&matched[1:,i+1]
            bands={'all':support,'down':support&(binning[1:,i]==1),'anchor':support&(binning[1:,i]==2),
                   'up':support&(binning[1:,i]>2)}
            report[m]={k:earlier.pair_summary(observed,reference,h,rx) for k,h in bands.items()}
        aggregate.append(report)
    bench.write_json(root/'same_coverage_anchor.json',dict(side=side,baseline=earlier.BASELINES[side],
                    dose_anchor=.003,panels=aggregate[:2],combined=aggregate[2]))
    print('LADDER_ANCHOR_AUDIT_COMPLETE',side,flush=True)


def main():
    m=argparse.ArgumentParser(description=__doc__)
    m.add_argument('stage',choices=('prepare','fit','predict','score','combine','audit-anchor'))
    m.add_argument('side',choices=('wisig','lora'))
    m.add_argument('project',type=Path)
    m.add_argument('root',type=Path)
    m.add_argument('--models',type=Path)
    m.add_argument('--panel',type=int,choices=(0,1),default=0)
    m.add_argument('--steps',type=int,default=2400)
    m.add_argument('--batch',type=int,default=32)
    a=m.parse_args()
    if a.stage=='prepare':
        prepare(a.project,a.side,a.root)
    elif a.stage=='fit':
        fit(a.project,a.side,a.root,a.steps,a.batch)
    elif a.stage=='predict':
        predict(a.project,a.side,a.root,a.models,a.batch,a.panel)
    elif a.stage=='score':
        score(a.project,a.side,a.root,a.panel)
    elif a.stage=='combine':
        combine(a.project,a.side,a.root)
    else:
        audit_anchor(a.project,a.side,a.root)


if __name__=='__main__':
    main()
