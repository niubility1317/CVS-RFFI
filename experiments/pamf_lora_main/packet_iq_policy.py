"""Source-trained packet correction direction, dose, and rejection."""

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
from . import parallel_iq_direction as net
from . import parallel_iq_study as prev


MODES=('packet_grid','packet_curve','packet_shape')
BASELINES={'wisig':'original_dura_v1','lora':'official_native_real_gain'}
SEEDS=(2026121119,2026121121)
TRAIN_SEED=2026121117
DOSES=(.003,.006,.012)
NAMES=('strong','gain_original','budget_original','gain_fixed','budget_fixed',
       *(f'{mode}_{kind}' for mode in MODES for kind in ('served','fixed','matched','gain_matched','budget_matched')))
NUM_DIRECTIONS=8


def panel(project,side,which):
    history=np.concatenate([prev.panel(project,side,p)[0] for p in prev.SEEDS])
    if which:
        history=np.concatenate((history,panel(project,side,0)[0]))
    return prev.old.panel(project,side,seed=SEEDS[which],exclude=history)


def prepare(project,side,out,which):
    prev.old.prepare(project,side,out,selection=panel(project,side,which))


def power(z):
    return z.abs().square().mean((-1,-2))


def units(rows,received_rms):
    rms=power(rows).sqrt()
    valid=rms>1e-7*received_rms.clamp_min(1e-8)
    scale=torch.where(valid,received_rms/rms.clamp_min(1e-12),0.)
    return rows*scale[...,None,None],valid


def direction_bank(base,proposals,y):
    ref=base[:,None]
    ratio=(proposals*ref.conj()).real/(ref.abs().square()+.02*ref.abs().square().mean(-1,keepdim=True)+1e-9)
    gain=ref*ratio.clamp(-.3,.3)
    raw=torch.cat((proposals,-proposals,gain,-gain),1)
    rms=y.abs().square().mean(-1).sqrt()
    directions,valid=units(raw,rms[:,None])
    return directions,valid


def geometry(fork,y):
    features,base,proposals=net.geometry(fork(y))
    directions,valid=direction_bank(base,proposals,y)
    return features,base,proposals,directions,valid


class PacketPolicy(nn.Module):
    def __init__(self,mode,width=40):
        super().__init__()
        self.mode=mode
        self.stem=nn.Sequential(nn.Conv1d(12,width,5,padding=2),nn.SiLU(),
                                nn.Conv1d(width,width,3,padding=1),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(width+4,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.attention=nn.Linear(width,1)
        self.readout=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),
                                   nn.Linear(width,len(DOSES) if mode=='packet_grid' else 2))

    def forward(self,features,base,directions,y):
        stem=self.stem(features).transpose(1,2)[:,None].expand(-1,NUM_DIRECTIONS,-1,-1)
        received=net.block(y,base.shape[-1])
        scale=y.abs().square().mean(-1).clamp_min(1e-8)[:,None,None]
        ed=directions.abs().square().mean(-1)
        aux=torch.stack(((ed/scale).clamp_min(1e-8).log().clamp(-15,8)*.2,
                         ((directions*base[:,None].conj()).real.mean(-1)/scale).clamp(-4,4),
                         ((directions*base[:,None].conj()).imag.mean(-1)/scale).clamp(-4,4),
                         ((directions*received[:,None].conj()).real.mean(-1)/scale).clamp(-4,4)),-1)
        token=self.local(torch.cat((stem,aux),-1))
        weights=self.attention(token).softmax(-2)
        pooled=(weights*token).sum(-2)
        out=self.readout(torch.cat((pooled,token.mean(-2)),-1))
        if self.mode=='packet_grid':
            return out*.001
        projection=.3*out[...,0].tanh()
        risk=.0005*out[...,1].tanh()
        doses=out.new_tensor(DOSES)
        score=2*doses*projection[...,None]-doses.square()
        return score-risk[...,None]*doses/.003


def clip_valid(base,directions,y,valid):
    rms=y.abs().square().mean(-1).sqrt()
    local=base.abs()[:,None]+.05*rms[:,None,None,None]
    # A packet-scale dose also bounds isolated peaks near vanishing IQ.
    peak=(directions.abs()/local.clamp_min(1e-7)).amax((-1,-2))
    return valid[...,None]&(peak[...,None]*directions.real.new_tensor(DOSES)<.3)


def decided(utilities,valid,directions,threshold=None,dose_index=None):
    allowed=valid
    score=utilities
    if dose_index is not None:
        score=score[...,dose_index:dose_index+1]
        allowed=allowed[...,dose_index:dose_index+1]
    score=score.masked_fill(~allowed,-float('inf'))
    best,idx=score.flatten(1).max(-1)
    if dose_index is None:
        direction=idx//len(DOSES)
        dose=utilities.new_tensor(DOSES)[idx%len(DOSES)]
    else:
        direction=idx
        dose=torch.full_like(best,DOSES[dose_index])
    allow=best.isfinite()
    if threshold is not None:
        allow=allow&(best>threshold)
    dose=torch.where(allow,dose,0.)
    chosen=directions[torch.arange(len(idx),device=idx.device),direction]
    return chosen*dose[:,None,None],dose,best


def gold(data,shape=False):
    _,base,directions,valid,x,y,clean=data
    target=net.aligned_reference(base,x)
    level=y.abs().square().mean(-1).clamp_min(1e-8)
    projection=(directions*(target-base)[:,None].conj()).real.mean((-1,-2))/level[:,None]
    d=projection.new_tensor(DOSES)
    utility=2*projection[...,None]*d-d.square()
    if shape:
        w=directions[:,:,None]*d[None,None,:,None,None]
        loss=net.shape_worsening(base[:,None,None],w,target[:,None,None],
                                 level[:,None,None,None,None]).mean(-1)
        utility=utility-.4*loss
    utility=torch.where(clean[:,:,None],-3*d.square(),utility)
    return utility.clamp(-.012,.012),clip_valid(base,directions,y,valid)


def output(model,data):
    features,base,directions,_,_,y,_=data
    return model(features,base,directions,y)


def objective(model,data,mode):
    estimated=output(model,data)
    actual,valid=gold(data,mode=='packet_shape')
    error=(estimated-actual)/.0005
    error=F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none')
    over=(estimated-actual).clamp_min(0)/.0005
    fit=((error+.25*over)*valid).sum()/valid.sum().clamp_min(1)
    def ranking(z):
        z=z.flatten(1).masked_fill(~valid.flatten(1),-.1)
        return torch.cat((z.new_zeros(len(z),1),z),-1)/.00035
    preference=-(ranking(actual).softmax(-1)*ranking(estimated).log_softmax(-1)).sum(-1).mean()
    return fit+.35*preference


@torch.no_grad()
def cache(fork,bank,rows,batch):
    indices=rows.tolist()
    clean=bank['clean'][indices].cuda()
    y=torch.cat((clean,bank['left'][indices].cuda(),bank['right'][indices].cuda()))
    parts=[geometry(fork,v) for v in y.split(batch)]
    features,base,_,dirs,valid=(torch.cat(what) for what in zip(*parts,strict=True))
    mask=(torch.arange(len(y),device=y.device)<len(rows))[:,None]
    return features,base,dirs,valid,clean.repeat(3,1),y,mask


@torch.no_grad()
def calibration(model,data,batch,mode):
    features,base,dirs,valid,x,y,clean=data
    blocks=torch.arange(len(y),device=y.device).split(batch)
    values=torch.cat([output(model,tuple(z[j] for z in data)) for j in blocks])
    valid=clip_valid(base,dirs,y,valid)
    _,_,maxima=decided(values,valid,dirs)
    finite=maxima.isfinite()
    c=maxima[clean.squeeze(1)&finite]
    v=maxima[(~clean.squeeze(1))&finite]
    if not c.numel() or not v.numel():
        raise ValueError('No source calibration coverage')
    lower=max(.000015,float(torch.quantile(c,.99,interpolation='higher')))
    quantiles=torch.quantile(v,v.new_tensor([.4,.65,.85])).tolist()
    options=sorted({lower,*[max(lower,u) for u in quantiles]})
    x=net.aligned_reference(base,x)
    level=y.abs().square().mean(-1).clamp_min(1e-8)
    clean=clean.squeeze(1)
    risk=[]
    for t in options:
        edit,dose,_=decided(values,valid,dirs,t)
        actual=(2*(edit*(x-base).conj()).real.mean((-1,-2))-power(edit))/level
        penalty=1.5*F.relu(-actual)
        if mode=='packet_shape':
            penalty=penalty+.4*net.shape_worsening(base,edit,x,level[:,None,None]).mean(-1)
        cost=torch.where(clean,3*dose.square(),-actual+penalty).mean()
        risk.append((float(cost),-t))
    cost,neg=min(risk)
    return cost,-neg


def fit(project,side,out,steps,batch):
    fork=net.Fork(project,side)
    path=project/'runs'/prev.old.U_RUN[side]/'legal-source-pairs.pt'
    bank=torch.load(str(path),map_location='cpu',mmap=True,weights_only=True)
    rows=bank['source_group_rows']
    groups=np.asarray(rows.tolist() if torch.is_tensor(rows) else rows)
    train,val=prev.partitions(groups,side)
    if len(set(bank['physical_u_rows']))!=len(groups):
        raise ValueError('Only unique held-out physical source-U partitions allowed')
    fork.smoke(bank['left'][val[:2].tolist()].cuda())
    print('PACKET_SOURCE_REAL_CHECKPOINT_SMOKE',side,flush=True)
    training=cache(fork,bank,train,batch)
    validation=cache(fork,bank,val,batch)
    del fork,bank
    print('PACKET_SOURCE_TRAIN_CACHE_READY',side,len(training[0]),len(validation[0]),flush=True)
    for mode in MODES:
        torch.manual_seed(TRAIN_SEED)
        model=PacketPolicy(mode).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
        best=float('inf')
        for step in range(1,steps+1):
            ids=torch.randint(len(training[0]),(batch,),device='cuda:0')
            opt.zero_grad(set_to_none=True)
            data=tuple(z[ids] for z in training)
            loss=objective(model,data,mode)
            if not bool(loss.isfinite()):
                raise ValueError('Nonfinite packet fitting objective')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            sched.step()
            if step==1 or step%160==0 or step==steps:
                cost,threshold=calibration(model,validation,batch,mode)
                if cost<best:
                    best=cost
                    fixed=dict(mode=mode,side=side,step=step,steps=steps,threshold=threshold,score=cost,
                               seed=TRAIN_SEED,state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
                print('PACKET_FIT',side,mode,step,float(loss),cost,flush=True)
        with (out/f'{mode}.pt').open('xb') as f:
            torch.save(fixed,f)
        print('PACKET_FROZEN',side,mode,fixed['step'],fixed['threshold'],flush=True)


@torch.no_grad()
def predict(project,side,out,models,batch,which):
    ids,rx,day=panel(project,side,which)
    fork=net.Fork(project,side)
    teacher=identity.reader(project,side)
    gain,tg=cf.load(project,cf.SOURCE_PANEL,side,'gain_project')
    low,tl=cf.load(project,prev.FROZEN_BOUNDED,side,'budget_003')
    heads={}
    for mode in MODES:
        fixed=torch.load(models/f'{mode}.pt',weights_only=True,map_location='cpu')
        if (fixed['mode'],fixed['side'],fixed['seed'])!=(mode,side,TRAIN_SEED) or not np.isfinite(fixed['threshold']):
            raise ValueError('Mismatched frozen source packet policy')
        head=PacketPolicy(mode).cuda().eval().requires_grad_(False)
        head.load_state_dict(fixed['state'],strict=True)
        heads[mode]=(head,fixed['threshold'])
    z=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
    fork.smoke(z)
    if teacher(z).shape!=(2,identity.CLASSES_PER_SIDE[side]):
        raise ValueError('Invalid native frozen recognizer')
    print('PACKET_SOURCE_RECOGNIZER_SMOKE',side,which,flush=True)
    records=[]
    for scene in bench.SCENES:
        study=bench.load_npz(out/f'{scene}.npz')
        if str(study['side'])!=side or str(study['scene'])!=scene or any(
            not np.array_equal(study[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
            raise ValueError('Physical source panel mismatch')
        parts=[]
        for t in range(0,len(ids),batch):
            y=io.arr_tensor(study['raw'][t:t+batch],'cuda:0')
            features,base,p,directions,valid=geometry(fork,y)
            yrms=y.abs().square().mean(-1).sqrt()
            limits=clip_valid(base,directions,y,valid)
            signed=net.signed_actions(p)
            g=net.physical_actions(signed,y,base,'gain_project')
            l=net.budget_actions(signed,y,'budget_003')
            gain_native=cf.action(gain,features,g,'gain_project',tg)
            low_native=cf.action(low,features,l,'budget_003',tl)
            gain_direction=cf.action(gain,features,g,'gain_project',-float('inf'))
            low_direction=cf.action(low,features,l,'budget_003',-float('inf'))

            def same_windows(*rows):
                return torch.stack([q.abs().amax(-1)>0 for q in rows]).all(0)[...,None]

            # All fixed-dose controls modify exactly the same common windows.
            window=same_windows(gain_direction,low_direction)
            valid_at_fixed=limits[...,0]
            bank_windows=(directions.abs().amax(-1)>0)|~valid_at_fixed[...,None]
            window=window&bank_windows.all(1)[...,None]&valid_at_fixed.any(1)[:,None,None]
            g0,okg=cf.with_dose(gain_direction*window,yrms,.003)
            l0,okl=cf.with_dose(low_direction*window,yrms,.003)
            peak_limit=.3*(base.abs()+.05*yrms[:,None,None])
            feasible=lambda e:(e.abs()<=peak_limit).flatten(-2).all(-1)
            fixed_support=okg&okl&feasible(g0)&feasible(l0)
            fixed_indices=[3,4]
            edits=[torch.zeros_like(base),gain_native,low_native,g0,l0]
            support=[]
            for mode in MODES:
                model,threshold=heads[mode]
                utility=model(features,base,directions,y)
                if not bool(utility.isfinite().all()):
                    raise ValueError('Nonfinite packet utilities')
                edit,dose,_=decided(utility,limits,directions,threshold)
                forced,_,_=decided(utility,limits,directions,dose_index=0)
                forced,ok=cf.with_dose(forced*window,yrms,.003)
                fixed_support=fixed_support&ok&feasible(forced)
                fixed_indices.append(len(edits)+1)
                matched_window=same_windows(edit,gain_direction,low_direction)
                matched,ok=cf.with_dose(edit*matched_window,yrms,dose)
                gm,kg=cf.with_dose(gain_direction*matched_window,yrms,dose)
                bm,kb=cf.with_dose(low_direction*matched_window,yrms,dose)
                keep=ok&kg&kb&(dose>0)&feasible(matched)&feasible(gm)&feasible(bm)
                match=[q*keep[:,None,None] for q in (matched,gm,bm)]
                if bool(keep.any()):
                    ratios=torch.stack([power(q[keep]).sqrt()/yrms[keep] for q in match])
                    if not torch.allclose(ratios,dose[keep][None].expand_as(ratios),rtol=2e-5,atol=1e-7):
                        raise ValueError('Accepted-edit comparison lost matched dose')
                support.append(keep)
                edits.extend((edit,forced,*match))
            for j in fixed_indices:
                edits[j]=edits[j]*fixed_support[:,None,None]
            if bool(fixed_support.any()):
                rms=torch.stack([power(edits[j][fixed_support]).sqrt() for j in fixed_indices])
                target=.003*yrms[fixed_support][None].expand_as(rms)
                if not torch.allclose(rms,target,rtol=2e-5,atol=1e-7):
                    raise ValueError('All fixed-dose rows require exact RMS on common support')
            logits=teacher(base.flatten(-2))
            if not bool(logits.isfinite().all()):
                raise ValueError('Nonfinite reference')
            ref=logits.argmax(1)
            predictions=[]
            for edit in edits:
                active=(edit!=0).flatten(-2).any(-1)
                after=ref.clone()
                if bool(active.any()):
                    yhat=teacher((base[active]+edit[active]).flatten(-2))
                    if not bool(yhat.isfinite().all()):
                        raise ValueError('Nonfinite counterfactual prediction')
                    after[active]=yhat.argmax(1)
                predictions.append(after)
            pack=torch.stack(edits)
            parts.append((np.asarray(torch.stack(predictions).tolist(),np.int16),np.asarray(fixed_support.tolist()),
                          np.asarray(torch.stack(support).tolist()),
                          np.asarray((power(pack).sqrt()/yrms.clamp_min(1e-8)).tolist())))
        p,f,m,d=(np.concatenate(x,axis=-1) for x in zip(*parts,strict=True))
        records.append((p,f,m,d))
        print('PACKET_SOURCE_PREDICTED',side,which,scene,len(ids),int(f.sum()),m.sum(-1).tolist(),flush=True)
    p,f,m,d=(np.stack(x) for x in zip(*records,strict=True))
    bench.save_npz(out/'predictions.npz',ids=ids,rx=rx,day=day,views=bench.SCENES,modes=NAMES,
                   predictions=p,fixed_support=f,matched_support=m,doses=d)


def pair_summary(a,b,mask,rx,seed=2026121123):
    d=a.astype(np.int8)-b.astype(np.int8)
    per=(d*mask).sum(0)
    count=mask.sum(0)
    n=int(count.sum())
    if not n:
        return dict(n=0,net=0,ci95_pp=None,gained=0,lost=0)
    rng=np.random.default_rng(seed)
    strata=[np.flatnonzero(rx==r) for r in np.unique(rx)]
    samples=np.concatenate([rng.choice(i,(2500,len(i))) for i in strata],axis=-1)
    den=np.maximum(1,count[samples].sum(-1))
    ci=(100*np.quantile(per[samples].sum(-1)/den,[.025,.975])).tolist()
    return dict(n=n,net=int(per.sum()),ci95_pp=ci,gained=int(((d>0)&mask).sum()),lost=int(((d<0)&mask).sum()))


def score(project,side,out,which):
    ids,rx,day=panel(project,side,which)
    z=bench.load_npz(out/'predictions.npz')
    p=z['predictions']
    if (p.shape!=(7,len(NAMES),len(ids)) or p.min()<0 or p.max()>=identity.CLASSES_PER_SIDE[side]
        or tuple(z['modes'])!=NAMES or tuple(z['views'])!=bench.SCENES or any(
        not np.array_equal(z[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Full truth-blind prediction matrix must be fixed before scoring')
    truth=identity.source_truth(project,side,ids,rx)
    correct=p==truth[None,None]
    all_cases=np.ones_like(correct[1:,0],dtype=bool)
    fixed=z['fixed_support'][1:].astype(bool)
    reference=correct[1:,0]
    def get(k):
        return correct[1:,NAMES.index(k)]
    rows={}
    for i,k in enumerate(NAMES):
        rows[k]=dict(correct=correct[:,i].sum(-1).tolist(),paired=pair_summary(correct[1:,i],reference,all_cases,rx),
                     clean_changed=int((z['doses'][0,i]>0).sum()),active=int((z['doses'][1:,i]>0).sum()),
                     mean_dose=float(z['doses'][1:,i].mean()))
    contrast={}
    for j,mode in enumerate(MODES):
        accepted=z['matched_support'][1:,j].astype(bool)
        contrast[mode]=dict(
            fixed_vs_gain=pair_summary(get(mode+'_fixed'),get('gain_fixed'),fixed,rx),
            fixed_vs_budget=pair_summary(get(mode+'_fixed'),get('budget_fixed'),fixed,rx),
            matched_vs_gain=pair_summary(get(mode+'_matched'),get(mode+'_gain_matched'),accepted,rx),
            matched_vs_budget=pair_summary(get(mode+'_matched'),get(mode+'_budget_matched'),accepted,rx))
    bench.write_json(out/'score.json',dict(side=side,baseline=BASELINES[side],panel=which,n=len(ids),
                    views=bench.SCENES,rows=rows,comparisons=contrast,fixed_support=int(fixed.sum())))
    print('PACKET_SOURCE_TRUTH_LAST_COMPLETE',side,which,len(ids),flush=True)



def combine(project,side,out):
    panels=[panel(project,side,k) for k in range(2)]
    if np.intersect1d(panels[0][0],panels[1][0]).size:
        raise ValueError('Independent confirmation panels overlap')
    arr=[bench.load_npz(out/f'panel{k}'/'predictions.npz') for k in range(2)]
    prior=[json.loads((out/f'panel{k}'/'score.json').read_text(encoding='utf8')) for k in range(2)]
    for k,(p,metadata,s) in enumerate(zip(arr,panels,prior,strict=True)):
        if s['side']!=side or s['panel']!=k or any(not np.array_equal(p[n],a)
            for n,a in zip(('ids','rx','day'),metadata,strict=True)):
            raise ValueError('Cannot aggregate unmatched independent scores')
    rx=np.concatenate([x[1] for x in panels])
    truth=np.concatenate([identity.source_truth(project,side,ids,r) for ids,r,_ in panels])
    correct=np.concatenate([p['predictions'] for p in arr],axis=-1)==truth[None,None]
    matched=np.concatenate([p['matched_support'] for p in arr],axis=-1)[1:]
    fixed=np.concatenate([p['fixed_support'] for p in arr],axis=-1)[1:]
    def rows(k):
        return correct[1:,NAMES.index(k)]
    first=rows('strong')
    all_cases=np.ones_like(first)
    out_rows={}
    for j,mode in enumerate(MODES):
        key=mode+'_served'
        primary=pair_summary(rows(key),first,all_cases,rx)
        gain=pair_summary(rows(mode+'_matched'),rows(mode+'_gain_matched'),matched[:,j],rx)
        budget=pair_summary(rows(mode+'_matched'),rows(mode+'_budget_matched'),matched[:,j],rx)
        fixed_gain=pair_summary(rows(mode+'_fixed'),rows('gain_fixed'),fixed,rx)
        fixed_budget=pair_summary(rows(mode+'_fixed'),rows('budget_fixed'),fixed,rx)
        split_net=[s['rows'][key]['paired']['net'] for s in prior]
        clean=[s['rows'][key]['correct'][0]-s['rows']['strong']['correct'][0] for s in prior]
        equivalent=(gain,budget)
        passes=(all(n>0 for n in split_net) and all(n>=0 for n in clean) and primary['ci95_pp'][0]>0 and
                all(a['net']>=0 for a in equivalent) and any(a['ci95_pp'] and a['ci95_pp'][0]>0 for a in equivalent))
        out_rows[mode]=dict(primary=primary,panel_net=split_net,clean_net=clean,same_dose_vs_gain=gain,
                            same_dose_vs_budget=budget,fixed_vs_gain=fixed_gain,fixed_vs_budget=fixed_budget,
                            active=sum(s['rows'][key]['active'] for s in prior),stable=bool(passes))
    bench.write_json(out/'combined.json',dict(side=side,baseline=BASELINES[side],n=len(truth),results=out_rows))
    print('PACKET_INDEPENDENT_CONFIRMATION_COMPLETE',side,len(truth),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','fit','predict','score','combine'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--panel',choices=(0,1),type=int,default=0)
    p.add_argument('--batch',type=int,default=28)
    p.add_argument('--steps',type=int,default=2400)
    a=p.parse_args()
    if a.stage=='prepare':
        prepare(a.project,a.side,a.root,a.panel)
    elif a.stage=='fit':
        fit(a.project,a.side,a.root,a.steps,a.batch)
    elif a.stage=='predict':
        predict(a.project,a.side,a.root,a.models,a.batch,a.panel)
    elif a.stage=='score':
        score(a.project,a.side,a.root,a.panel)
    else:
        combine(a.project,a.side,a.root)


if __name__=='__main__':
    main()
