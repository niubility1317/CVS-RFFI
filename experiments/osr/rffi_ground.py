"""Ground training, holdout predictions, and transfer of frozen weights to registration."""
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from experiments.pamf_phase2_practical.io import read, require, write
from experiments.pamf_phase2_practical.fast_transfer import to_numpy,to_tensor
from .rffi_models import CPAR,jr_models,paired_loss,spectrum,augment,prototypes,distance
from .rffi_ho import HoRFFI,svib,knn


def context():
    import experiments
    cfg = read(os.environ.get('RFFI_EXPERIMENT_CONFIG','configs/rffi_ground.json'))
    project = Path.cwd().parents[1]
    for key in ['ground_release','ground_parent']:
        experiments.__path__.append(str(project/'releases'/(cfg[key]+'-release')/'experiments'))
    from experiments.pamf_open_ground.source import ground_context
    _,contract,files = ground_context(project)
    root = project/'runs'/cfg['run_id']
    require(Path.cwd().name==cfg['run_id']+'-release' and root.is_dir(),'Wrong launch directory')
    return cfg,project,root,contract,files


def baseline_config(project,cfg,action):
    return read(project/'runs'/cfg['ground_parent']/'configs'/(action+'__'+cfg['ground_label']+'.json'))


def tensor(x):
    return to_tensor(np.ascontiguousarray(x),'cuda',np.float32)


def array(x):
    return to_numpy(x,np.float32)


def smoke(project,cfg):
    # The old support-trained checkpoint is used only by the matched old-model audit.
    from .rffi_recover import verify_inventory
    prev = project/'runs'/cfg['old_train']/'osr'
    verify_inventory(read('configs/rffi_compare.json'),read(prev/'frozen.json'))
    a = torch.load(prev/'cpar-6.pt',weights_only=True,map_location='cpu')
    m = CPAR().eval()
    m.load_state_dict(a['model'])
    with torch.no_grad():
        require(torch.isfinite(m(torch.ones(2,2,256))).all(),'Invalid reference probe')
    print('FROZEN_MODEL_SMOKE_PASS',flush=True)


def sat_data(x,idx,rx,day,ids,seed):
    from experiments.cric_dura_comparison.evaluation import VIEWS
    from leo_practical.channel import Config,receiver_for_session,stable_seed,normalize_input
    from leo_practical.residual import ResidualChannel
    slots = np.random.default_rng(seed).permutation(len(idx))%6
    views = np.empty((len(idx),2,256),np.float32)
    for j,scene in enumerate(VIEWS[1:]):
        cfg = Config(fs_hz=25e6,fc_hz=2462e6,scenario=scene,processing_route='residual',
                     mode='post_sync',equalization_enabled=False,reference_snr_db=30.,boundary='reflect')
        for m in np.flatnonzero(slots==j):
            i = idx[m]
            hw = receiver_for_session(cfg,20261016423,f'rx{rx[i]}:day{day[i]}:eq1')
            z,_ = normalize_input(x[i,0].astype(float)+1j*x[i,1].astype(float))
            y,meta = ResidualChannel(cfg,stable_seed(seed,'L_s',scene,ids[i]),hw).process(np.pad(z,(0,24)))
            require(len(y)==280 and meta['numerical_filter_latency_samples']==24,'Delay compensation')
            views[m] = np.stack([y.real[24:280],y.imag[24:280]])
    require(np.isfinite(views).all(),'Invalid satellite training input')
    return views,to_tensor(slots,'cuda',np.int64)


def networks(row):
    if row=='ho':
        return (HoRFFI().cuda(),)
    if row=='cpar':
        return (CPAR().cuda(),)
    require(row=='jr','Unknown ground model')
    return jr_models(6,'cuda')


def features(row,nets,x):
    if row=='ho':
        z,h,_ = nets[0](x)
        return z,h
    if row=='cpar':
        return nets[0](x),None
    spec = spectrum(x)
    return nets[1](spec),nets[0](spec)


def cpar_step(net,x,sat,c):
    v,t = c['weak_views'],c['temperature']
    y = torch.arange(6,device=x.device).repeat_interleave(5)
    profile = c.get('profile','paper')
    z = net(torch.cat([augment(x,v,False,profile),augment(torch.cat((x,sat)),1,True,profile)]))
    p = F.normalize(z[:len(x)*v].reshape(6,5,v,-1).mean((1,2)),dim=1)
    logit = z[len(x)*v:]@p.T/t
    ce = paired_loss(logit,y.repeat(2),.68,c['smoothing'])
    # Only the original views train the supervised contrastive objective.
    z = z[:-len(x)]
    lab = torch.cat((y.repeat_interleave(v),y))
    diag = torch.eye(len(z),device=x.device,dtype=torch.bool)
    pos = (lab[:,None]==lab)&~diag
    logp = F.log_softmax((z@z.T/t).masked_fill(diag,-torch.inf),1)
    sup = -(logp.masked_fill(~pos,0).sum(1)/pos.sum(1)).mean()
    return ce,sup,logit[:len(x)],p.detach()


def draw_batches(seed,recipe,pl_start):
    # Use independent RNGs for L and U. Never skip the last examples in a permutation.
    gen = np.random.default_rng(seed)
    ug = np.random.default_rng(seed+1)
    u = ug.permutation(56700)
    pos = steps = 0
    for epoch in range(1,recipe.get('max_epochs',4)+1):
        x = np.stack([gen.permutation(1050)+i*1050 for i in range(6)])
        ordered = x.reshape(6,210,5).transpose(1,0,2).reshape(210,30)
        if recipe['batch']==30:
            batches = ordered
        else:
            # Shuffle within the complete balanced stream to avoid repeated class offsets.
            batches = np.array_split(gen.permutation(ordered.ravel()),np.arange(32,6300,32))
        rows = []
        for idx in batches:
            if steps==recipe.get('steps'):
                break
            steps += 1
            ui = None
            if steps>=pl_start:
                b = 2*len(idx)
                ui = u[pos:pos+b]
                pos += len(ui)
                if len(ui)<b:
                    u=ug.permutation(len(u))
                    pos=b-len(ui)
                    ui=np.concatenate((ui,u[:pos]))
            rows.append((idx,ui))
        if rows:
            yield epoch,rows
        if steps==recipe.get('steps'):
            break


@torch.no_grad()
def validation(row,nets,v,y,db):
    for net in nets:
        net.eval()
    total = 0.
    if row=='jr':
        bank = nets[1](db)
    for x,target in zip(v.split(256),y.split(256)):
        z,h = features(row,nets,x)
        loss = F.cross_entropy(h,target,reduction='none')
        if row=='jr':
            # Deterministic average over all five mismatches, balanced 1:1 with genuine pairs.
            d2 = (z[:,None]-bank[None]).square().sum(-1)
            same = F.one_hot(target,6)
            loss += .5*((same*d2).sum(1)+((1-same)*F.relu(1.-d2)).sum(1)/5)
        total = total+loss.sum()
    return float(total/len(y))


def jr_pairs(sia,spectra,db,pred,y,margin):
    name = torch.where(torch.rand(len(y),device=y.device)<.5,pred,
                       torch.randint(len(db),y.shape,device=y.device))
    u,w = sia(torch.cat([spectra,db[name]])).chunk(2)
    d = (u-w).square().sum(1)
    return torch.where(name==y,d,F.relu(margin-d))


def fixed_indices(cfg):
    _,group=next(draw_batches(cfg['seed'],cfg['cpar'],cfg['train']['pl_start_step']))
    return group[0][0]


def pseudo_loss(row,nets,x,prototype,threshold,db=None):
    def logits():
        if row=='cpar':
            return nets[0](x)@prototype.T/.1
        if row=='jr':
            return nets[0](spectrum(x))
        return nets[0](x)[1]
    nets[0].eval()
    with torch.no_grad():
        conf,y = logits().softmax(1).max(1)
        keep = conf>=threshold
    nets[0].train()
    score = logits()
    per = F.cross_entropy(score,y,reduction='none')
    if row=='jr':
        # Only accepted PL pairs enter the verifier; rejected U must not fit its BN statistics.
        accepted = keep.nonzero().flatten()
        if len(accepted):
            pl_sia = jr_pairs(nets[1],spectrum(x[accepted]),db,score[accepted].argmax(1),
                              y[accepted],1.)
            per = per.index_add(0,accepted,pl_sia)
    loss = (per*keep).mean()
    return loss,(F.one_hot(y,6)*keep[:,None]).sum(0),conf.sum()


def train(row,cfg,x,sat,slots,unlabeled,out,v,yv):
    c = cfg[row]
    plan = cfg['train']
    require((plan['u_ratio'],plan['pl_threshold'],plan['pl_weight'],plan['sat_weight'],
             plan['pl_start_step'])==(2,.95,1.,.68,401),'Unmatched augmentation and PL')
    nets = networks(row)
    params = [p for net in nets for p in net.parameters()]
    if row=='cpar':
        opt = torch.optim.AdamW(params,lr=c['lr'],weight_decay=c['weight_decay'])
    else:
        opt = torch.optim.Adam(params,lr=c['lr'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=c['lr_patience']-1,
                    factor=c['lr_factor'],threshold=0.)
    best,stale,chosen,best_weights = float('inf'),0,0,None
    db = None
    if row=='jr':
        spec = torch.cat([spectrum(b) for b in x.split(256)])
        db = spec.view(6,-1,*spec.shape[1:]).mean(1)
    rng = np.random.default_rng(cfg['seed'])
    history = []
    steps = 0
    exposure = torch.zeros(6,device=x.device,dtype=torch.long)
    y = torch.arange(6,device=x.device).repeat_interleave(len(x)//6)
    seen = np.zeros(56700,bool)
    fixed = fixed_indices(cfg) if cfg.get('fixed_support') else None
    if fixed is not None:
        require(row=='cpar' and len(np.unique(fixed))==30,'Wrong fixed training support')
    for epoch,groups in draw_batches(cfg['seed'],c,plan['pl_start_step']):
        for net in nets:
            net.train()
        totals = torch.zeros(5,device=x.device)
        accepted = torch.zeros(6,device=x.device,dtype=torch.long)
        noise = clusters = count = useen = 0
        for indices,ui in groups:
            idx = to_tensor(fixed if fixed is not None else indices,x.device,np.int64)
            batch = len(idx)
            target = y[idx]
            scenes = slots[idx]
            exposure.scatter_add_(0,scenes,torch.ones_like(scenes))
            a,b = x[idx],sat[idx]
            prototype = None
            if row=='cpar':
                ce,aux,logits,prototype = cpar_step(nets[0],a,b,c)
            elif row=='ho':
                z,h,lv = nets[0](torch.cat([a,b]),sample=True)
                ce = paired_loss(h,target.repeat(2),.68)
                aux,no,ng = svib(z[:batch],lv[:batch],c,rng)
                noise += no
                clusters += ng
                logits = h[:batch]
            else:
                original = spec[idx]
                both = torch.cat([original,spectrum(b)])
                h = nets[0](both)
                ce = paired_loss(h,target.repeat(2),.68)
                logits = h[:batch]
                direct,aug = jr_pairs(nets[1],both,db,h.argmax(1),target.repeat(2),c['margin']).chunk(2)
                aux = direct.mean()+plan['sat_weight']*aug.mean()
            pl = conf = ce.new_zeros(())
            if ui is not None:
                ux = unlabeled[to_tensor(ui,x.device,np.int64)]
                pl,hist,conf = pseudo_loss(row,nets,ux,prototype,plan['pl_threshold'],db)
                accepted += hist
                useen += len(ui)
                seen[ui] = True
            opt.zero_grad(set_to_none=True)
            (ce+aux+plan['pl_weight']*pl).backward()
            opt.step()
            steps += 1
            totals += torch.stack([ce.detach()*batch,aux.detach()*batch,(logits.argmax(1)==target).sum(),
                                   pl.detach()*batch,conf/2])
            count += batch
        ce,aux,acc,pl,conf = (totals/count).tolist()
        require(np.isfinite([ce,aux,acc,pl,conf]).all(),'Nonfinite training')
        rec = dict(epoch=epoch,steps=steps,ce=ce,aux=aux,train_top1=acc,lr=opt.param_groups[0]['lr'],
                   labeled=count,pl_loss=pl,u_seen=useen,accepted=int(accepted.sum()),
                   pl_histogram=accepted.tolist(),mean_conf=conf*count*2/useen if useen else None)
        if row=='ho':
            rec.update(noise_fraction=noise/count,clusters_per_batch=clusters/len(groups))
        if row!='cpar':
            valid=validation(row,nets,v,yv,db)
            require(np.isfinite(valid),'Invalid validation loss')
            rec['val_loss']=valid
            # Only the shared semi-supervised stage can produce a deployed checkpoint.
            if useen:
                scheduler.step(valid)
            if not useen:
                rec['warmup_only']=True
            elif valid<best:
                best,stale,chosen=valid,0,epoch
                best_weights=[{k:t.detach().cpu().clone() for k,t in net.state_dict().items()} for net in nets]
            else:
                stale+=1
            rec.update(stale=stale,best_epoch=chosen)
        print('TRAIN',row,rec,flush=True)
        history.append(rec)
        if row!='cpar' and stale>=c['patience']:
            break
    require(sum(t['u_seen'] for t in history)>0 and int(exposure.sum())==sum(t['labeled'] for t in history)
            and (fixed is not None or int(exposure.min())>0),'Missing satellite or U training')
    if row=='cpar':
        require(steps==800,'Wrong CPAR duration')
        chosen = epoch
    else:
        require(stale==c['patience'] or epoch==c['max_epochs'],'Premature stop')
        for net,weights in zip(nets,best_weights,strict=True):
            net.load_state_dict(weights)
    for net in nets:
        net.eval()
    with (out/'ground.pt').open('xb') as f:
        torch.save([net.state_dict() for net in nets],f)
    return nets,dict(method=row,history=history,selected_epoch=chosen,steps=steps,
                     unique_u=int(seen.sum()),selected_steps=history[chosen-1]['steps'],
                     stop='paper_800' if row=='cpar' else ('patience' if stale==c['patience'] else 'max_epochs'),
                     parameters=sum(p.numel() for p in params),sat_exposure=exposure.tolist(),
                     state_bytes=(out/'ground.pt').stat().st_size)


@torch.no_grad()
def post_fit(row,nets,x,center=None,scale=None,batch=256):
    zz,yy = [],[]
    for b in x.split(batch):
        z,h = features(row,nets,b)
        if row=='cpar' and center is not None:
            h = -distance(z,center,scale)
        zz.append(z)
        if h is not None:
            yy.append(h.argmax(1))
    return torch.cat(zz),torch.cat(yy) if yy else None


@torch.no_grad()
def ground_eval(row,cfg,project,contract,files,out,nets,x,v,order,vr,vd,info):
    from experiments.pamf_open_ground.source import simulate
    from experiments.pamf_open_ground.metrics import threshold
    from experiments.cric_dura_comparison.evaluation import VIEWS,handle,reject_truth
    centers = scale = None
    if row=='cpar':
        torch.manual_seed(cfg['seed']+1)
        weak = torch.cat([nets[0](augment(t,8,False,cfg['cpar'].get('profile','paper'))) for t in x.split(32)])
        centers,scale = prototypes(weak.view(6,len(x)//6,8,-1),2)
    z,p = post_fit(row,nets,x,centers,scale)
    if row=='ho':
        # Balanced sample from the original labelled source gallery, never used in Phase2.
        pick = np.random.default_rng(cfg['seed']).choice(1050,500,replace=False)
        gallery = z.view(6,1050,-1)[:,to_tensor(pick,z.device,np.int64)]
    info['train_accuracy'] = float((p==torch.arange(6,device=x.device).repeat_interleave(len(x)//6)).float().mean())
    if cfg.get('fixed_support'):
        # LOO true-class cosine takes the place of the unavailable 15-domain L gallery.
        f = z.view(6,5,-1)
        ref = F.normalize(f.sum(1,keepdim=True)-f,dim=-1)
        info['proxy_threshold'] = float(torch.quantile((f*ref).sum(-1),.05))
    else:
        grid = array(z).reshape(6,15,70,-1).transpose(1,0,2,3)
        info['proxy_threshold'] = threshold(grid)
    info['no_target_fit'] = True
    info['seed'] = cfg['seed']
    info['peak_fit_mib'] = torch.cuda.max_memory_reserved()/2**20
    write(out/'freeze.json',info)
    print('FROZEN',row,info['selected_epoch'],info['train_accuracy'],info['sat_exposure'],flush=True)
    for scene in VIEWS:
        idx = order[:,:,:300 if scene=='clean' else 20].ravel()
        data = v[idx] if scene=='clean' else simulate(v,idx,vr,vd,contract['role_ids']['V'],scene)
        z,pred = post_fit(row,nets,tensor(data),centers,scale)
        require(torch.isfinite(z).all(),'Invalid V representation')
        np.savez(out/('V_'+scene+'.npz'),ids=np.asarray(contract['role_ids']['V'])[idx],
                 z=array(z),pred=to_numpy(pred,np.int64))
    test = baseline_config(project,cfg,'predict')
    reject_truth(test)
    require(test['classes']==contract['classes'] and read(test['source_contract'])==contract,'F0 mismatch')
    for task,count in [('cross_rx',126000),('cross_both',42000)]:
        base = test['tests'][task]['views_root']
        m,ids,pos = handle(base,test['classes'])
        require(len(ids)==count,'Test count mismatch')
        for scene in VIEWS:
            file = m['clean_ref'] if scene=='clean' else Path(m.get('observations_root',base))/(scene+'.npy')
            data = np.load(file,allow_pickle=False,mmap_mode='r')
            preds,nearest = [],[]
            for i in range(0,count,cfg['eval_batch']):
                j = slice(i,i+cfg['eval_batch'])
                b = tensor(data[pos[j] if pos is not None else j])
                z,h = features(row,nets,b)
                if row=='cpar':
                    h = -distance(z,centers,scale)
                if row=='ho':
                    nearest.append(knn(z,gallery,15)[0])
                preds.append(torch.where(h.isfinite().all(1),h.argmax(1),-1))
            pred = to_numpy(torch.cat(preds),np.int64)
            require(len(pred)==count and pred.min()>=0,'Bad frozen direct predictions')
            extra = dict(knn15=to_numpy(torch.cat(nearest),np.int64)) if nearest else {}
            np.savez(out/f'{task}_{scene}.npz',ids=ids,pred=pred,**extra)
            print('TEST_PREDICTED',row,task,scene,count,flush=True)


def run(row):
    cfg,project,root,contract,files = context()
    require(row in cfg['methods'],'Unregistered model')
    from experiments.pamf_open_ground.source import source_rows
    out = root/row
    out.mkdir()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    # Ground students start with no inherited state. Probe the original source-only teacher separately.
    from experiments.pamf_open_ground.source import ground_context,frozen
    rt,_,_ = ground_context(project)
    teacher = frozen(rt,contract,'cuda:0')
    with torch.no_grad():
        probe = teacher.features(torch.randn(2,2,256,device='cuda'))
        require(torch.isfinite(probe).all(),'Invalid source checkpoint probe')
    del teacher,probe
    torch.cuda.empty_cache()
    print('SOURCE_SMOKE_PASS',row,flush=True)
    torch.manual_seed(cfg['seed'])
    start = perf_counter()
    raw,l,lr,ld = source_rows(files,contract,'L_s')
    v,order,vr,vd = source_rows(files,contract,'V')
    idx = l.transpose(1,0,2).ravel()
    x = tensor(raw[idx])
    extra,slots = sat_data(raw,idx,lr,ld,contract['role_ids']['L_s'],cfg['train_augment_seed'])
    print('GROUND_SAT',row,len(x),torch.bincount(slots).tolist(),flush=True)
    t = perf_counter()
    with np.load(files/'U_s_index.npz',allow_pickle=False) as uindex:
        require(uindex['ids'].tolist()==contract['role_ids']['U_s'],'Wrong U roles')
    unlabeled = np.load(files/'U_s_x.npy',allow_pickle=False)
    require(unlabeled.shape==(56700,2,256),'Wrong U dimensions')
    nets,info = train(row,cfg,x,tensor(extra),slots,tensor(unlabeled),out,
                      tensor(v[order.ravel()]),torch.arange(6,device='cuda').repeat_interleave(300).repeat(15))
    for net,weights in zip(nets,torch.load(out/'ground.pt',map_location='cuda',weights_only=True),strict=True):
        net.load_state_dict(weights)
    with torch.no_grad():
        require(torch.isfinite(features(row,nets,x[:2])[0]).all(),'Frozen student probe failed')
    info.update(training_s=perf_counter()-t,setup_s=t-start)
    if cfg.get('fixed_support'):
        fixed=fixed_indices(cfg)
        info['fixed_source_indices']=idx[fixed].tolist()
        x=x[to_tensor(fixed,x.device,np.int64)]
    ground_eval(row,cfg,project,contract,files,out,nets,x,v,order,vr,vd,info)
    from .rffi_transfer import transfer
    transfer(row,cfg,project,out,nets)
    write(out/'predicted.json',dict(method=row,seed=cfg['seed'],truth_read=False,query_fit=False,
          gpu=os.environ['CUDA_VISIBLE_DEVICES'],seconds=perf_counter()-start,
          peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('ALL_FROZEN',row,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
