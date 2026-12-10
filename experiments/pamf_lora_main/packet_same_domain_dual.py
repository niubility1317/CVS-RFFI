"""Fit both native recovery methods within each dataset and test their joint IQ restoration."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_counterfactual as cf
from . import packet_dose_ladder as ladder
from . import packet_iq_policy as packet
from . import parallel_iq_direction as net
from . import parallel_iq_study as previous
from .w24_packet_unet import PacketUNet
from .w24_native_spectral_innovation import SpectralInnovation


PARENT='20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01'
MODE='marginal_mean'
NAMES=('strong','fixed_same_structure','other_branch','heads_only','joint')
SEED=2026121151


def energy(z):
    return z.abs().square().mean(-1)


class WiSigRealGain(nn.Module):
    """The native real-gain backbone and innovation in contiguous WiSig coordinates."""

    def __init__(self):
        super().__init__()
        self.core=PacketUNet(across_chirps=True,center=32)
        self.innovation=SpectralInnovation(phase_aware=True)

    def forward(self,y):
        frames=y.unflatten(-1,(8,32))
        scale=frames.abs().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
        obs=frames/scale
        coherence=(obs[...,1:]*obs[...,:-1].conj()).mean(-1,keepdim=True).abs().clamp(0,1)
        edges=torch.cat((frames[...,:24],frames[...,-24:]),-1)
        shape=self.core(obs,coherence,scale,edges)[-1]
        state=obs+.5*(shape-obs)
        edit=self.innovation(obs,state)
        return y+(.5*(shape-obs)*scale).flatten(-2),y+((state-obs+edit)*scale).flatten(-2)


def lora_gain(branch,y):
    """The native LoRa path with one pass returning both intermediate and final IQ."""
    frames=y.unflatten(-1,(8,1024))
    with torch.no_grad():
        tracked,rot,coherence,*_=branch.tracker.track(torch.stack((frames.real,frames.imag),2))
        rms=tracked.abs().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
        obs=tracked/rms
        edges=torch.cat((frames[...,:24],frames[...,-24:]),-1)
    recovered=branch.core(obs,coherence.unsqueeze(-1),rms,edges)[-1]
    delta=.5*(recovered-obs)
    coarse=y+(delta*rot*rms).flatten(-2)
    innovation=branch.core.innovation(obs,obs+delta)
    return coarse,coarse+(innovation*rot*rms).flatten(-2),(obs,rot,rms)


def dura_forward(branch,y):
    from experiments.pamf_r46_cuda_graph import program as original
    from experiments.pamf_r65_inference.program import reused_map

    raw=net.pair(y)
    coarse=branch.frozen.coarse(raw)
    action,var=original.estimate(branch.frozen.estimator,raw,coarse)
    current=net.complex_iq(coarse)
    logvar=(var.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,y.shape[-1])
    for index,prior in enumerate(branch.prior):
        error=y-action(current)
        adj=action.adjoint(error)
        whiten=net.pair(adj)
        whiten=whiten/(whiten.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        context=torch.cat((raw,coarse,net.pair(current),whiten,logvar),1)
        guess=net.complex_iq(coarse+net.SCALE*prior(context))
        current=reused_map(action,guess,current,var[:,None],adj)
        if index==0:
            first=current
    return first,current,error,action,var


def complex_from_frames(y,edit,rot,rms):
    return y+(edit*rot*rms).flatten(-2)


class NativeBranches(nn.Module):
    def __init__(self,project,side):
        super().__init__()
        from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy
        from experiments.cric_dura_comparison.io import read
        from .dura_real_gain_fit import LORA_GAIN,activate_wisig_archive,lora_prior
        from .dura_gain_stack import GAIN_RUN

        self.side=side
        numerical_policy()
        root=project/'releases'
        activate(read(root/f'{GAIN_RUN}-release'/'runtime.json'))
        if side=='wisig':
            # Reuse the exact frozen R69 baseline; the WiSig real-gain branch starts anew.
            self.dura=net.Fork(project,side).dura
            self.gain=WiSigRealGain()
        else:
            gain_release=root/f'{LORA_GAIN}-release'
            activate_wisig_archive(gain_release)
            activate_wisig_archive(Path(read(gain_release/'runtime.json')['w24_release_root']))
            _,_,self.gain=lora_prior(project)
            import experiments
            dura_code=str(root/'pamf_stage2_inference_20261021_r01'/'experiments')
            if dura_code not in experiments.__path__:
                experiments.__path__.insert(0,dura_code)
            from experiments.pamf_r65_four_route.stage_polyphase import StageDistilled
            # With no parent supplied, this constructor builds a random R69 skeleton.
            self.dura=StageDistilled()

    @property
    def anchor(self):
        return self.dura if self.side=='wisig' else self.gain

    @property
    def new(self):
        return self.gain if self.side=='wisig' else self.dura

    def parts(self,y):
        if self.side=='wisig':
            middle,primary,residual,_,_=dura_forward(self.dura,y)
            _,other=self.gain(y)
            return middle,primary,other,residual
        middle,primary,(obs,rot,rms)=lora_gain(self.gain,y)
        blocks=obs.reshape(-1,256)
        _,other,error,_,_=dura_forward(self.dura,blocks)
        other=complex_from_frames(y,other.reshape_as(obs)-obs,rot,rms)
        residual=(error.reshape_as(obs)*rot*rms).flatten(-2)
        return middle,primary,other,residual

    def new_only(self,y,x):
        if self.side=='wisig':
            c,g=self.gain(y)
            return simple_loss(g,y,x)+.20*simple_loss(c,y,x)
        # Use a random contiguous 256-point tile in each native chirp in each
        # update; the same R69 graph is applied to all four tiles at inference.
        with torch.no_grad():
            shape=y.unflatten(-1,(8,1024))
            framed,rot,*_=self.gain.tracker.track(torch.stack((shape.real,shape.imag),2))
            rms=framed.abs().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
            obs=framed/rms
            ref=x.unflatten(-1,(8,1024))*rot.conj()/rms
            index=torch.randint(4,(len(y),8,1,1),device=y.device).expand(-1,-1,-1,256)
            obs=obs.unflatten(-1,(4,256)).gather(2,index).flatten(0,2)
            ref=ref.unflatten(-1,(4,256)).gather(2,index).flatten(0,2)
        first,restored,_,action,var=dura_forward(self.dura,obs)
        clean=net.aligned_reference(net.block(obs,256),ref).flatten(-2)
        eta=action(clean)-obs
        measurable=F.avg_pool1d(net.pair(eta),9,stride=1,padding=4).square().mean()
        observed_noise=energy(eta.detach()).clamp_min(1e-5).log()
        uncertainty=F.smooth_l1_loss(var.reshape(-1).clamp_min(1e-5).log(),observed_noise)
        return simple_loss(restored,obs,ref)+.20*simple_loss(first,obs,ref)+.10*measurable+.005*uncertainty


def simple_loss(output,y,x):
    target=net.aligned_reference(net.block(y,y.shape[-1]),x).flatten(-2)
    baseline=energy(y-target)
    loss=energy(output-target)/(baseline+.01*energy(y)+1e-8)
    return loss.mean()


def checkpoint(model,amp,dose,threshold,root,side,phase,steps):
    payload=dict(side=side,phase=phase,steps=steps,threshold=threshold.detach().cpu().tolist(),
                 branches=model.state_dict(),amplitude=amp.state_dict(),dose=dose.state_dict())
    with (root/f'{phase}.pt').open('xb') as out:
        torch.save(payload,out)


def candidate_data(model,y):
    mid,b,other,r=model.parts(y)
    features,base,p=net.geometry((y,mid,b,other,r))
    pure=net.physical_actions(net.signed_actions(p),y,base,'gain_project')
    return features,base,pure,other


def edit_direction(amp,features,pure,y,differentiable):
    _,_,utilities=amp(features,pure,'gain_project')
    i=utilities.argmax(1,keepdim=True)
    selected=.8*pure.gather(1,i[...,None].expand(-1,-1,-1,pure.shape[-1])).squeeze(1)
    if differentiable:
        soft=.8*(pure*(utilities/.15).softmax(1)[...,None]).sum(1)
        selected=selected.detach()+(soft-soft.detach())
    rms=energy(y).clamp_min(1e-8).sqrt()
    p=selected.abs().square().mean((-1,-2))
    norm=p.clamp_min(1e-20).sqrt()
    valid=norm>1e-7*rms
    scale=torch.where(valid,rms/norm,0.)
    return selected*scale[:,None,None],valid


def decision(amp,dose,features,base,pure,y,threshold,*,differentiable=False):
    direction,valid=edit_direction(amp,features,pure,y,differentiable)
    safe=ladder.safe_grid(direction[:,None],base)[:,0]&valid[:,None]
    evidence=ladder.tiled_evidence(direction[:,None],base,y)[:,0]
    scores=dose(features,evidence)
    if not bool(scores.detach().isfinite().all()):
        raise ValueError('Nonfinite packet dose')
    hard,_=ladder.dose_selection(scores,safe,threshold)
    chosen=hard
    if differentiable:
        _,interval=ladder.ladder_tensors(scores)
        softened=((scores-threshold)/.035).sigmoid()*safe
        soft=(softened.cumprod(1)*interval).sum(1)
        chosen=hard.detach()+(soft-soft.detach())
    return (base+direction*chosen[:,None,None]).flatten(-2),direction,safe,evidence


def dose_target(features,base,direction,safe,evidence,y,x,clean):
    wanted=net.aligned_reference(base,x)
    level=energy(y).clamp_min(1e-8)
    value=ladder.dose_value(base,direction[:,None],wanted,level,False)[:,0]
    return features,evidence,safe,value,value,clean


@torch.no_grad()
def thresholds(model,amp,dose,bank,calibration,batch):
    ids=calibration.tolist()
    x=bank['clean'][ids].cuda()
    y=torch.cat((x,bank['left'][ids].cuda(),bank['right'][ids].cuda()))
    tags=torch.arange(len(y),device=y.device)<len(x)
    parts=[]
    for a,b,c in zip(y.split(batch),x.repeat(3,1).split(batch),tags.split(batch),strict=True):
        f,base,pure,_=candidate_data(model,a)
        direction,valid=edit_direction(amp,f,pure,a,False)
        safe=ladder.safe_grid(direction[:,None],base)[:,0]&valid[:,None]
        evidence=ladder.tiled_evidence(direction[:,None],base,a)[:,0]
        parts.append(dose_target(f,base,direction,safe,evidence,a,b,c))
    cost,cutoff,usage=ladder.dose_check(dose,tuple(torch.cat(t) for t in zip(*parts,strict=True)),MODE)
    return torch.tensor(cutoff,device='cuda:0'),cost,usage


def clean_batch(bank,physical,batch):
    choices=torch.randint(len(physical),(batch,))
    rows=physical[choices.tolist()].tolist()
    x=bank['clean'][rows].cuda()
    order=torch.randint(3,(batch,1),device=x.device)
    left=bank['left'][rows].cuda()
    right=bank['right'][rows].cuda()
    y=torch.where(order==0,x,torch.where(order==1,left,right))
    return y,x,order.squeeze(1)==0


def group_deviation(params,reference):
    return torch.stack([(p-q).square().mean() for p,q in zip(params,reference,strict=True)]).mean()


def step_update(loss,opt,params):
    if not bool(loss.isfinite()):
        raise ValueError('Nonfinite same-dataset training objective')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    return torch.nn.utils.clip_grad_norm_(params,3.,error_if_nonfinite=True)


def fit(project,side,root,batch,new_steps,heads_steps,joint_steps):
    torch.manual_seed(SEED)
    model=NativeBranches(project,side).cuda().eval()
    pure,gain_guard=cf.load(project,cf.SOURCE_PANEL,side,'gain_project')
    dose,cutoff=ladder.load_head(project/'runs'/PARENT/side/'models',side,MODE)
    source=project/'runs'/previous.old.U_RUN[side]/'legal-source-pairs.pt'
    bank=torch.load(str(source),map_location='cpu',mmap=True,weights_only=True)
    physical=bank['physical_u_rows']
    if len(set(physical))!=len(physical):
        raise ValueError('Expected source-only unique physical packets')
    rows=bank['source_group_rows']
    groups=np.asarray(rows.tolist() if torch.is_tensor(rows) else rows)
    train,calibration=previous.partitions(groups,side)

    test=bank['left'][calibration[:2].tolist()].cuda()
    if side=='wisig':
        with torch.no_grad():
            first,actual,_,_,_=dura_forward(model.dura,test)
            from experiments.pamf_stage2_inference.program import outputs
            expected=net.complex_iq(outputs(model.dura,net.pair(test),reuse=True)[0])
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=3e-6)
    else:
        with torch.no_grad():
            _,actual,_=lora_gain(model.gain,test)
            torch.testing.assert_close(actual,model.gain(test),rtol=2e-5,atol=3e-6)
    print('DUAL_BASELINE_NO_QUERY_SMOKE',side,flush=True)

    model.anchor.requires_grad_(False)
    model.new.requires_grad_(True)
    params=list(model.new.parameters())
    opt=torch.optim.AdamW(params,lr=.00025,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,new_steps,eta_min=.00002)
    for step in range(1,new_steps+1):
        y,x,_=clean_batch(bank,train,batch)
        loss=model.new_only(y,x)
        n=step_update(loss,opt,params)
        if step==1 and not bool(n>0):
            raise ValueError('New native branch did not receive gradients')
        opt.step()
        sched.step()
        if step==1 or step%80==0 or step==new_steps:
            print('DUAL_NEW_BRANCH_FIT',side,step,float(loss.detach()),float(n),flush=True)
    with (root/'branch_only.pt').open('xb') as out:
        torch.save(dict(side=side,steps=new_steps,state=model.new.state_dict()),out)
    print('DUAL_NEW_BRANCH_FROZEN',side,new_steps,flush=True)

    model.new.requires_grad_(False)
    pure.requires_grad_(True)
    dose.requires_grad_(True)
    hp=list(pure.parameters())+list(dose.parameters())
    for phase,n_steps in (('heads_only',heads_steps),('joint',joint_steps)):
        jointly=phase=='joint'
        if jointly:
            model.anchor.requires_grad_(True)
            if side=='lora':
                model.gain.tracker.requires_grad_(False)
            model.new.requires_grad_(True)
        anchor=[p for p in model.anchor.parameters() if p.requires_grad]
        other=[p for p in model.new.parameters() if p.requires_grad]
        fixed=[p.detach().clone() for p in anchor]
        groups=[{'params':hp,'lr':.0001}]
        if jointly:
            groups.extend(({'params':anchor,'lr':.000012},{'params':other,'lr':.000035}))
        opt=torch.optim.AdamW(groups,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n_steps,eta_min=.000005)
        for step in range(1,n_steps+1):
            y,x,is_clean=clean_batch(bank,train,batch)
            features,base,proposals,alternate=candidate_data(model,y)
            final,direction,safe,evidence=decision(pure,dose,features,base,proposals,y,cutoff,
                                                  differentiable=True)
            aligned=net.aligned_reference(base.detach(),x).flatten(-2)
            baseline=energy(y-aligned)+.02*energy(y)+1e-8
            rec=energy(final-aligned)/baseline
            keep=energy(final-y)/(.01*energy(y)+1e-8)
            wave=torch.where(is_clean,.8*keep,rec).mean()
            amp_loss=net.objective(pure,features.detach(),base.detach(),proposals.detach(),x,y,
                                   is_clean[:,None],'gain_project')
            with torch.no_grad():
                targets=dose_target(features.detach(),base.detach(),direction.detach(),safe,
                                    evidence.detach(),y,x,is_clean)
            dose_loss=ladder.dose_loss(dose,targets,MODE)
            loss=wave+.12*amp_loss+.15*dose_loss
            if jointly:
                loss=loss+.30*simple_loss(alternate,y,x)+.08*simple_loss(base.flatten(-2),y,x)
                loss=loss+10.*group_deviation(anchor,fixed)
            n=step_update(loss,opt,(*hp,*anchor,*other))
            if jointly and step==1:
                for label,group in (('primary',anchor),('counterpart',other),('heads',hp)):
                    if not any(p.grad is not None and bool(p.grad.detach().abs().max()>0) for p in group):
                        raise ValueError(f'No joint gradient into {label}')
                    print('DUAL_JOINT_GRADIENT_CONFIRMED',side,label,flush=True)
            opt.step()
            sched.step()
            if step==1 or step%80==0 or step==n_steps:
                print('DUAL_JOINT_FIT',side,phase,step,float(loss.detach()),float(n),flush=True)
        cutoff,cost,usage=thresholds(model,pure,dose,bank,calibration,batch)
        checkpoint(model,pure,dose,cutoff,root,side,phase,n_steps)
        print('DUAL_STAGE_FROZEN',side,phase,n_steps,cost,usage,flush=True)


def restore_model(project,side,root,phase):
    model=NativeBranches(project,side).cuda().eval().requires_grad_(False)
    amp,_=cf.load(project,cf.SOURCE_PANEL,side,'gain_project')
    dose,_=ladder.load_head(project/'runs'/PARENT/side/'models',side,MODE)
    state=torch.load(root/f'{phase}.pt',map_location='cpu',weights_only=True)
    if (state['side'],state['phase'])!=(side,phase):
        raise ValueError('Frozen model source or phase differs')
    model.load_state_dict(state['branches'],strict=True)
    amp.load_state_dict(state['amplitude'],strict=True)
    dose.load_state_dict(state['dose'],strict=True)
    cutoff=torch.tensor(state['threshold'],device='cuda:0')
    if cutoff.shape!=(len(ladder.DOSES),) or not bool(cutoff.isfinite().all()):
        raise ValueError('Invalid same-domain dose calibration')
    return model,amp,dose,cutoff


def retained_panel(project,side,index):
    old=project/'runs'/PARENT/side/f'panel{index}'
    ids,rx,day=ladder.selection(old,side,index)
    q=bench.load_npz(old/'predictions.npz')
    if (str(q['side'])!=side or int(q['panel'])!=index or tuple(q['views'])!=bench.SCENES
        or tuple(q['modes'])!=ladder.NAMES or q['predictions'].shape!=(7,len(ladder.NAMES),len(ids))
        or any(not np.array_equal(q[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Historical comparison is not the exact same frozen physical panel')
    return old,ids,rx,day,q


@torch.no_grad()
def predict(project,side,root,models,panel,batch):
    old,ids,rx,day,q=retained_panel(project,side,panel)
    head=restore_model(project,side,models,'heads_only')
    joint=restore_model(project,side,models,'joint')
    f=identity.reader(project,side)
    sample=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
    probe=f(sample)
    if probe.shape!=(2,identity.CLASSES_PER_SIDE[side]) or not bool(probe.isfinite().all()):
        raise ValueError('Unexpected frozen same-domain identity reader')
    for m,amp,dose,t in (head,joint):
        g,b,p,_=candidate_data(m,sample)
        r,*_=decision(amp,dose,g,b,p,sample,t)
        if not bool(r.isfinite().all()):
            raise ValueError('Frozen joint restore no-query smoke')
    print('DUAL_READER_SMOKE_PASS',side,panel,flush=True)
    previous=q['predictions'][:,[0,ladder.NAMES.index('marginal_mean_pure')]]
    result=[]
    agreement=[]
    for s,scene in enumerate(bench.SCENES):
        signals=bench.load_npz(old/f'{scene}.npz')
        if (str(signals['side'])!=side or str(signals['scene'])!=scene or
            any(not np.array_equal(signals[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Fixed source input mismatch')
        parts=[]
        ref=[]
        for start in range(0,len(ids),batch):
            y=io.arr_tensor(signals['raw'][start:start+batch],'cuda:0')
            h=[]
            for model,amp,dose,t in (head,joint):
                feat,base,proposal,alt=candidate_data(model,y)
                x,*_=decision(amp,dose,feat,base,proposal,y,t)
                h.append((x,base,alt))
            x,base,alt=h[0]
            waves=(base.flatten(-2),alt,x,h[1][0])
            out=[f(w) for w in waves]
            if not all(a.shape==(len(y),identity.CLASSES_PER_SIDE[side]) and bool(a.isfinite().all()) for a in out):
                raise ValueError('Invalid frozen prediction')
            pred=[np.asarray(a.argmax(1).tolist(),np.int16) for a in out]
            parts.append(np.stack(pred[1:]))
            ref.append(pred[0])
        preds=np.concatenate(parts,axis=-1)
        replay=np.concatenate(ref)
        agreement.append(replay==previous[s,0])
        result.append(np.concatenate((previous[s],preds),axis=0))
        print('DUAL_PREDICTED',side,panel,scene,len(ids),int((~agreement[-1]).sum()),flush=True)
    bench.save_npz(root/'predictions.npz',side=side,panel=panel,ids=ids,rx=rx,day=day,
                   views=bench.SCENES,modes=NAMES,predictions=np.stack(result),
                   strong_replay_match=np.stack(agreement))
    print('DUAL_PREDICTIONS_FROZEN',side,panel,flush=True)


def score(project,side,root):
    sets=[]
    for i in (0,1):
        _,ids,rx,day,q=retained_panel(project,side,i)
        a=bench.load_npz(root/f'panel{i}'/'predictions.npz')
        p=a['predictions']
        if (str(a['side'])!=side or int(a['panel'])!=i or tuple(a['modes'])!=NAMES or
            tuple(a['views'])!=bench.SCENES or p.shape!=(7,len(NAMES),len(ids)) or
            p.min()<0 or p.max()>=identity.CLASSES_PER_SIDE[side] or
            a['strong_replay_match'].shape!=(7,len(ids)) or
            any(not np.array_equal(a[j],v) for j,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Both predictions must freeze on original physical IDs before source scoring')
        sets.append((ids,rx,p,a['strong_replay_match']))
    if np.intersect1d(sets[0][0],sets[1][0]).size:
        raise ValueError('Source panels overlap')
    actual=[p==identity.source_truth(project,side,ids,rx)[None,None] for ids,rx,p,_ in sets]
    merged=np.concatenate(actual,axis=-1)
    native_rx=np.concatenate([s[1] for s in sets])

    def summary(a,rx):
        covered=np.ones_like(a[1:,0])
        comparison={}
        for i,k in enumerate(NAMES):
            comparison[k]=dict(correct=a[:,i].sum(-1).tolist(),
                strong=packet.pair_summary(a[1:,i],a[1:,0],covered,rx),
                fixed=packet.pair_summary(a[1:,i],a[1:,1],covered,rx),
                heads_only=packet.pair_summary(a[1:,i],a[1:,3],covered,rx),
                low_urban=packet.pair_summary(a[-1:,i],a[-1:,0],covered[-1:],rx))
        return comparison
    bench.write_json(root/'combined.json',dict(side=side,baseline=packet.BASELINES[side],source='fixed ladder source V',
                    n=merged.shape[-1],views=bench.SCENES,
                    primary_replay_disagreements=(~np.concatenate([p[3] for p in sets],axis=-1)).sum(1).tolist(),
                    panels=[summary(x,s[1]) for x,s in zip(actual,sets,strict=True)],results=summary(merged,native_rx)))
    print('DUAL_INDEPENDENT_SOURCE_TRUTH_LAST',side,merged.shape[-1],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit','predict','score'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--panel',type=int,choices=(0,1),default=0)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--new-steps',type=int,default=2000)
    p.add_argument('--heads-steps',type=int,default=480)
    p.add_argument('--joint-steps',type=int,default=1200)
    a=p.parse_args()
    if a.stage=='fit':
        fit(a.project,a.side,a.root,a.batch,a.new_steps,a.heads_steps,a.joint_steps)
    elif a.stage=='predict':
        predict(a.project,a.side,a.root,a.models,a.panel,a.batch)
    else:
        score(a.project,a.side,a.root)


if __name__=='__main__':
    main()
