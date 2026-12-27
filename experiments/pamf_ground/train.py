"""Phase1 only. One immutable ground job per paired arm, no deployment data interface."""
import sys
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from experiments.pamf_phase2_practical.io import activate,read,require,write
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from experiments.pamf_phase2_practical.data import observe
from experiments.pamf_phase2_practical.trisig_source import load as load_pamf,SOURCE_RUN
from .features import ARMS,Fingerprint,crop,export,load

SEED=2026092701
RECIPE='3ff8f4b7e85b5608f5b45350aa18081499a7ef1d'
RXS=(1,3,4,6,8)
DAYS=(1,2,3)
OLD=('14-10','14-7','20-15','20-19','6-15','8-20')
STEPS=840
VARIANTS=('pamf_spread','pamf_paired')
BATCH=64


def ground_context(project):
    # Only the original Phase1 runtime and F0 source metadata are needed.
    phase=project/'releases'/(SOURCE_RUN+'-release')
    parent=read(phase/'runtime.json')
    require(parent['run_id']==SOURCE_RUN and parent['code_commit']==RECIPE,'Unverified PAMF ancestry')
    source=project/'runs'/SOURCE_RUN/'F'/f'main_split-repl-shuffled_time-3view-s{SEED}'/'source'
    files=project/'runs'/'20261023-phase1-practical-residual-full2x2-m600-r01'/'data/source/F0'
    contract=project/'runs'/'20261021-phase1-CRIC-DURA-comparison-m153-r02'/'data/F0/source_contract.json'
    definition=project/'releases'/'20261030-phase2-group1-trisigtime-threepool-m4-r04-release'/'configs/pamf_ssl_trisigtime.json'
    rt=dict(phase1_release=str(phase),frozen_sources=parent['frozen_sources'],source_contract=str(contract),
            PAMF_definition=str(definition),PAMF_sources={str(SEED):str(source)})
    c=read(contract)
    require(c==read(files/'source_contract.json'),'F0 source role mismatch')
    check_contract(c)
    return rt,c,files


def check_contract(c):
    require(c['schema']=='core90_game_source_roles_v1' and tuple(c['classes'])==OLD
            and tuple(c['source_rxs'])==RXS and tuple(c['source_days'])==DAYS
            and c['checkpoint_init']=='scratch_only' and c['target_access_before_freeze'] is False
            and c['counts']=={'L_s':6300,'U_s':56700,'V':27000},'Wrong ground contract')
    # Role IDs only. Never open an unlabeled TX field.
    ids=c['role_ids']
    require(set(ids)==set(c['counts']) and all(len(ids[k])==count for k,count in c['counts'].items())
            and len(set().union(*(set(group) for group in ids.values())))==90000,'Physical roles overlap')


def source_rows(files,c,role):
    require(role in ('L_s','V'),'No other training or evaluation role')
    ids=c['role_ids'][role]
    with np.load(files/(role+'_index.npz'),allow_pickle=False) as index, \
         np.load(files/(role+'_metadata.npz'),allow_pickle=False) as meta:
        require(index['ids'].tolist()==ids==meta['ids'].tolist(),'F0 physical order mismatch')
        rx,day,y=(meta[k] for k in ('rx_i','day_i','y'))
    x=np.load(files/(role+'_x.npy'),allow_pickle=False,mmap_mode='r')
    require(x.shape==(len(ids),2,256),'Expected original center-256 ground source')
    order=np.stack([np.flatnonzero((rx==r)&(day==d)&(y==t)) for r in RXS for d in DAYS for t in range(6)])
    require(order.size==len(ids) and len(np.unique(order))==len(ids),'Wrong ground labels')
    return x,order.reshape(15,6,-1),rx,day


def practical(x,indices,rx,day,ids):
    mix=read('configs/pamf_phase2_practical_mixture_20261028.json')
    mix['receiver_seed']=2026122741
    pool=dict(scene_seed=2026122742,channel_seed=2026122743)
    return np.stack([observe(x[i],mix['scenarios'],sid=ids[i],session=f'ground:{rx[i]}/{day[i]}',
                             pool=pool,mixture=mix)[0] for i in indices])


@torch.no_grad()
def traces(reader,x,delayed,device,*,compare=False):
    # Hooks observe existing layers. The exact default-head output is checked again after freezing.
    a,b=[],[]
    net=reader.core.id_backbone
    ha=net.t1.register_forward_hook(lambda m,i,o:a.append(o))
    hb=net.pa_b2.register_forward_hook(lambda m,i,o:b.append(o))
    grids=[]
    logits=[]
    try:
        from experiments.pamf_phase2_practical.phase_orbit import rotate_eighth
        for start in range(0,len(x),BATCH):
            iq=x[start:start+BATCH]
            for j in range(8):
                feat=reader.features(to_tensor(rotate_eighth(iq,j),device,np.float32))
                if compare and j==0:
                    logits.append(reader.classify_features(feat))
            require(len(a)==len(b)==8,'Wrong PAMF activation count')
            grid=torch.cat((torch.stack(a).mean(0),torch.stack(b).mean(0)),dim=1)
            grids.append(crop(grid,delayed).contiguous())
            a.clear()
            b.clear()
    finally:
        ha.remove()
        hb.remove()
    if compare:
        original=[]
        for start in range(0,len(x),BATCH):
            z=reader.features(to_tensor(x[start:start+BATCH],device,np.float32))
            original.append(reader.classify_features(z))
        require(torch.equal(torch.cat(original),torch.cat(logits)),'Default head output changed')
    result=torch.cat(grids)
    require(bool(torch.isfinite(result).all()),'Nonfinite phase-averaged input')
    return result


def episodes(steps,seed):
    # All six known identities, always different receiver and date on the two sides.
    rng=np.random.default_rng(seed)
    order=np.stack([[rng.permutation(70) for _ in range(6)] for _ in range(15)])
    for step in range(steps):
        d=step%15
        r,t=divmod(d,3)
        other=((r+int(rng.integers(1,5)))%5)*3+(t+int(rng.integers(1,3)))%3
        j=5*((step//15)%14)
        yield d,other,order[d,:,j:j+5],np.stack([rng.choice(70,5,replace=False) for _ in range(6)])


def objective(support,probe,arm):
    # No learned classifier. Prototype comparisons are ephemeral, rebuilt per episode.
    centers=F.normalize(support.mean(1),dim=-1)
    scores=probe@centers.T
    target=torch.arange(6,device=probe.device)
    genuine=scores[target,:,target]
    metric=F.cross_entropy((scores*12.).reshape(-1,6),target.repeat_interleave(5))
    held=scores.masked_fill(torch.eye(6,device=probe.device,dtype=torch.bool)[:,None],-torch.inf).amax(2)
    # For each possible excluded device u, only compare its impostor wins to known i != u.
    pairs=~torch.eye(6,device=probe.device,dtype=torch.bool)
    comparison=held[:,None,:,None]-genuine[None,:,None,:]
    ranking=F.softplus(12.*(comparison[pairs]+.10)).mean()
    return metric+(.5*ranking if arm!='pamf_metric' else 0.),metric,ranking


def regularization(values):
    """RMS-normalized second moment of centered embeddings, plus same-physical-view loss."""
    z=values.transpose(0,1).reshape(2,-1,values.shape[-1])
    centered=z-z.mean(1,keepdim=True)
    gram=centered@centered.transpose(1,2)
    trace=gram.diagonal(dim1=1,dim2=2).sum(1)
    concentration=z.shape[-1]*(gram**2).sum((1,2))/trace.square().clamp_min(1.e-12)
    paired=.5*(z[0]-z[1]).square().sum(1).mean()
    return concentration.mean(),paired


def audit(net,reader,files,c,device):
    # V is only opened after export, with no gradient, fitted threshold or persisted prototype.
    x,order,rx,day=source_rows(files,c,'V')
    ix=order[:,:,:10].ravel()
    records={}
    for kind,iq in [('clean',np.array(x[ix],dtype='f')),('practical',practical(x,ix,rx,day,c['role_ids']['V']))]:
        h=traces(reader,iq,kind=='practical',device,compare=True)
        with torch.inference_mode():
            z=net(h).reshape(15,6,10,-1)
            center=F.normalize(z[:,:,:5].mean(2),dim=-1)
            probe=z[[(3*((r+1)%5)+(d+1)%3) for r in range(5) for d in range(3)],:,5:]
            score=torch.einsum('ncjd,ntd->ncjt',probe,center)
        s=to_numpy(score,np.float64)
        correct=(s.argmax(-1)==np.arange(6)[None,:,None]).mean()
        wins=[]
        for t in range(6):
            keep=np.arange(6)!=t
            m=s[:,:,:,keep].max(-1)
            delta=m[:,keep,:,None]-m[:,t,None,None,:]
            wins.append(float((delta>0).mean()+.5*(delta==0).mean()))
        records[kind]=dict(samples=len(ix),probes=450,top1=float(correct),proxy_auc=float(np.mean(wins)),
            proxy_by_device=wins,default_logit_max_abs_change=0.)
    return records


def run(arm):
    require(arm in ARMS+VARIANTS,'Unexpected ground branch')
    root=Path.cwd()
    require(root.name.endswith('-release'),'Expected dedicated release')
    project=root.parents[1]
    runroot=project/'runs'/root.name.removesuffix('-release')
    out=runroot/arm
    out.mkdir()
    t0=perf_counter()
    print('GROUND_WORKER',arm,os.getpid(),root,os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
    rt,c,files=ground_context(project)
    activate(rt)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED)
    device='cuda:0'
    reader=load_pamf(rt,SEED,device)['reader'].eval().requires_grad_(False)
    net=Fingerprint().to(device)
    smoke=traces(reader,np.random.default_rng(52).normal(size=(3,2,256)).astype('f'),False,device,compare=True)
    require(bool(torch.isfinite(net(smoke)).all()),'Nonfinite feature smoke')
    print('GROUND_NO_QUERY_SMOKE_PASS',arm,flush=True)
    x,order,rx,day=source_rows(files,c,'L_s')
    ix=order.ravel()
    sat=practical(x,ix,rx,day,c['role_ids']['L_s'])
    g=torch.stack([traces(reader,a,d,device) for a,d in ((np.array(x[ix],dtype='f'),False),(sat,True))])
    g=g.reshape(2,15,6,70,136,45)
    print('GROUND_TRAIN_INPUT',arm,len(ix),tuple(g.shape),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS)
    history=[]
    labels=torch.arange(6,device=device)[:,None]
    for step,(d,e,i,j) in enumerate(episodes(STEPS,SEED+1),1):
        a=g[:,d,labels,to_tensor(i,device,np.int64)]
        b=g[:,e,labels,to_tensor(j,device,np.int64)]
        values=net(torch.cat((a.flatten(0,2),b.flatten(0,2)))).reshape(2,2,6,5,-1)
        losses=[objective(values[0,view],values[1,view],arm) for view in range(2)]
        loss=sum(r[0] for r in losses)/2.
        if arm in VARIANTS:
            concentration,paired=regularization(values)
            loss=loss+.10*concentration
            if arm=='pamf_paired':
                loss=loss+paired
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step==1 or step%105==0:
            stats=[float(sum(v[i].detach() for v in losses)/2.) for i in (0,1,2)]
            print('GROUND_STEP',arm,step,float(loss.detach()),*stats[1:],flush=True)
            row=dict(step=step,loss=float(loss.detach()),metric=stats[1],ranking=stats[2])
            if arm in VARIANTS:
                row.update(concentration=float(concentration.detach()),pair_distance=float(paired.detach()))
            history.append(row)
    net.eval().requires_grad_(False)
    deploy=runroot/'deploy'
    deploy.mkdir(exist_ok=True)
    file=deploy/(arm+'.npz')
    export(net,file)
    frozen=load(file,device)
    with torch.no_grad():
        require(torch.equal(net(smoke),frozen(smoke)),'Weight reload changed output')
    print('GROUND_FROZEN',arm,STEPS,file.stat().st_size,flush=True)
    checks=audit(frozen,reader,files,c,device)
    write(out/'complete.json',dict(arm=arm,seed=SEED,base=SOURCE_RUN,base_commit=RECIPE,
        source_role='L_s',rows=len(ix),practical_rows=len(sat),steps=STEPS,
        ground_parameters=sum(p.numel() for p in net.parameters()),export_bytes=file.stat().st_size,
        target_reads=0,query_reads=0,unlabeled_reads=0,validation_updates=0,base_updates=0,
        default_head_updates=0,loss=history,validation=checks,peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20,
        seconds=perf_counter()-t0))
    print('GROUND_COMPLETE',arm,checks,flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
