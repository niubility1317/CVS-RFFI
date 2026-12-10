"""Train each evidence-conditioned recovery independently and score frozen source predictions."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_study as previous
from . import evidence_conditioned_recovery as candidate
from .observation_window_probe import CONFIG, load_bank, panel


DATA_SEED = 2026121203
MODEL_SEED = 2026121204
INPUTS = ('y','delta','taps','state','peer','trust')


def identical(a,b,keys):
    if any(not np.array_equal(a[k],b[k]) for k in keys):
        raise ValueError('Sources differ in physical ID, realization, or reception coordinates')


def pack(side, first, second, out):
    for name in ('fit','val'):
        left, right = [bench.load_npz(folder/f'{name}.npz') for folder in (first,second)]
        identical(left,right,('side','index','scene','group','y'))
        if str(left['side']) != side or str(left.get('target','x')) != 'x' or str(right['target']) != 'z':
            raise ValueError('Use the original same-side paired ground and receive signal caches')
        keep = ('side','index','scene','group','y','delta','taps','state','x')
        bench.save_npz(out/f'{name}.npz',**{k:left[k] for k in keep},z=right['x'])
        print('PAIRED_SOURCE_PACKED',side,name,len(left['index']),flush=True)


def features(out, side, files, peer_kind='single'):
    for name in files:
        source = bench.load_npz(out/f'{name}.npz')
        if str(source['side']) != side:
            raise ValueError('Cross-side peer feature input')
        measure=candidate.peer_evidence if peer_kind=='single' else candidate.consensus_evidence
        evidence = [measure(y,side) for y in source['y']]
        peer, trust = (np.stack(a) for a in zip(*evidence,strict=True))
        control={}
        if peer_kind=='consensus' and name=='test':
            a,b=(np.stack(a) for a in zip(*(candidate.peer_evidence(y,side) for y in source['y']),strict=True))
            control=dict(single_peer=a,single_trust=b)
        bench.save_npz(out/f'{name}-peers.npz',index=source['index'],scene=source['scene'],peer=peer,trust=trust,
                       peer_kind=peer_kind,**control)
        if name=='val':
            severity=source['state'][:,0]/((np.abs(source['y'])**2).mean(-1).clip(1e-9))
            real=severity[source['scene']!=0]
            clean_max=float(severity[source['scene']==0].max())
            p05=float(np.quantile(real,.05))
            strict=float(np.sqrt(clean_max*p05)) if clean_max<p05 else clean_max
            bench.write_json(out/'guard.json',dict(side=side,severity_p65=float(np.quantile(real,.65)),
                                                   strict_floor=strict,clean_max=clean_max,practical_p05=p05))
        print('VERIFIED_PEERS_READY',side,name,len(peer),float(trust.mean()),flush=True)


def test_pack(side, source, modelPath, policyPath, first, second, out, peer_kind='single', exclude_test=None):
    bank, group = load_bank(source,side)
    with np.load(first/'test-input.npz',allow_pickle=False) as a, np.load(second/'test-input.npz',allow_pickle=False) as b:
        reserved = np.concatenate((*previous.safe_split(group,side).values(),a['index'],b['index'],
                                   previous.observer.new_ids(group,side),bench.select(group,side)['held'],
                                   panel(group,CONFIG[side]['per_group'])))
    if exclude_test is not None:
        with np.load(exclude_test,allow_pickle=False) as history:
            if str(history['side'])!=side: raise ValueError('Reference held panel belongs to another side')
            reserved=np.concatenate((reserved,history['index']))
    rng = np.random.default_rng(DATA_SEED)
    sizes = {'wisig':12,'lora':36}
    fresh = np.sort(np.concatenate([rng.choice(np.setdiff1d(np.flatnonzero(group==r),reserved),sizes[side],replace=False)
                                    for r in np.unique(group)]))
    actual = previous.replay(bank,group,fresh,'test',side)
    front = joblib.load(modelPath)
    policy = json.loads(policyPath.read_text(encoding='utf-8'))
    if front['side'] != side or policy['side'] != side:
        raise ValueError('Frozen frontend must match held side')
    observe = previous.observer.physical_observations(actual['y'],side,front,policy)
    state = np.column_stack((observe['noise_power'][0],observe['interval'].T,observe['enabled'])).astype(np.float32)
    ids = dict(side=side,index=actual['index'],scene=actual['scene'],group=group[actual['index']])
    bench.save_npz(out/'test.npz',**ids,y=actual['y'].astype(np.complex64),delta=observe['directions'][0],
                   state=state,taps=observe['action'])
    bench.save_npz(out/'truth.npz',**ids,z=actual['z'],x=actual['x'])
    features(out,side,('test',),peer_kind)


def arr_tensor(a,device):
    raw = np.array(a,copy=True,order='C')
    typ = torch.complex64 if raw.dtype.kind == 'c' else torch.float32
    contiguous = raw.astype(np.complex64 if typ == torch.complex64 else np.float32,copy=False)
    return torch.frombuffer(contiguous,dtype=typ).reshape(contiguous.shape).to(device)


def np_complex(t):
    shaped = np.asarray(t.detach().contiguous().view(torch.float32).cpu().tolist(),dtype=np.float32)
    return shaped.view(np.complex64)


def gpu_rows(root,name,device):
    raw = bench.load_npz(root/f'{name}.npz')
    evidence = bench.load_npz(root/f'{name}-peers.npz')
    identical(raw,evidence,('index','scene'))
    fields = {**raw,**evidence}
    raw['peer_kind']=str(evidence.get('peer_kind','single'))
    output = {k:arr_tensor(fields[k],device) for k in (*INPUTS,'x','z','single_peer','single_trust') if k in fields}
    return raw,output


def shape_loss(estimate,target):
    pp = candidate.power(estimate)
    qq = candidate.power(target)
    corr = (estimate*target.conj()).mean(-1,keepdim=True).abs().square()
    return (1.-corr/(pp*qq).clamp_min(1e-10)).mean()


def objective(model,data,ids):
    args = [data[k][ids] for k in INPUTS]
    x,z = data['x'][ids],data['z'][ids]
    full,denoise,response = model(*args,reference=x)
    variance = candidate.power(args[0]-z).clamp_min(1e-7)
    noise = candidate.normalized_loss(denoise,z,variance)
    # Differential complex phase responds to changes in shape, but does
    # not impose a common phase or amplitude on the incoming packet.
    lag = 2
    phase = shape_loss(denoise[:,lag:]*denoise[:,:-lag].conj(),z[:,lag:]*z[:,:-lag].conj())
    loss = noise + .2*phase
    if model.mode=='innovation':
        proposed=denoise-args[0]
        ideal=z-args[0]
        signed=(proposed*ideal.conj()).real.mean(-1,keepdim=True)
        alignment=signed/(candidate.power(proposed)*variance).clamp_min(1e-12).sqrt()
        loss=loss+.25*(1.-alignment.clamp(-1.,1.)).mean()
    if response is not None:
        forward = candidate.normalized_loss(response,z,candidate.power(z).clamp_min(1e-7))
        loss = loss + .5*forward + .8*shape_loss(full,x) + .15*candidate.normalized_loss(full,z,variance)
    return loss


@torch.no_grad()
def validate(model,data,ids,batch):
    scores = [float(objective(model,data,part))*len(part) for part in ids.split(batch)]
    return sum(scores)/len(ids)


def train(side,mode,root,dest,device,steps,batch,width,seed):
    torch.manual_seed(seed)
    left,source = gpu_rows(root,'fit',device)
    right,valid = gpu_rows(root,'val',device)
    kind='consensus' if mode in candidate.CONSENSUS_MODES else 'single'
    if (str(left['side']) != side or str(right['side']) != side or np.intersect1d(left['index'],right['index']).size
            or left['peer_kind']!=kind or right['peer_kind']!=kind):
        raise ValueError('Training and checkpoint selection must use separate same-side physical IDs')
    model = candidate.EvidenceRecovery(mode,width).to(device)
    sel = torch.as_tensor(np.flatnonzero(left['scene']!=0).tolist(),device=device)
    val = torch.as_tensor(np.flatnonzero(right['scene']!=0).tolist(),device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.003)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00010)
    config = dict(side=side,mode=mode,steps=steps,batch=batch,width=width,seed=seed,
                  fit_packets=int(np.unique(left['index']).size),val_packets=int(np.unique(right['index']).size),
                  parameters=sum(p.numel() for p in model.parameters()))
    bench.write_json(dest/'config.json',config)
    best, at, snapshot = float('inf'), None, None
    for step in range(1,steps+1):
        ids = sel[torch.randint(len(sel),(batch,),device=device)]
        opt.zero_grad(set_to_none=True)
        loss = objective(model,source,ids)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite paired-source loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step(); sch.step()
        if step==1 or step%80==0 or step==steps:
            score=validate(model,valid,val,batch)
            if score<best:
                best,at,snapshot=score,step,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print('FIT',side,mode,step,steps,float(loss),score,flush=True)
    with (dest/'model.pt').open('xb') as file:
        torch.save(dict(config=config,best_step=at,value=best,state=snapshot),file)
    print('WEIGHTS_FROZEN',side,mode,at,best,flush=True)


def load_net(path,side,device,expected=None):
    data = torch.load(path,weights_only=True,map_location=device)
    item = data['config']
    if item['side'] != side or (expected is not None and item['mode']!=expected):
        raise ValueError('Restoration checkpoint side or mode differs from its registered row')
    net = candidate.EvidenceRecovery(item['mode'],item['width']).to(device).eval()
    net.load_state_dict(data['state'],strict=True)
    return net


@torch.no_grad()
def predict(side,root,output,model_dir,baseline,device,batch,modes,peer_baseline=None):
    test,fields = gpu_rows(root,'test',device)
    old = previous.restore_model(baseline,side,device)
    networks = [load_net(model_dir/m/'model.pt',side,device,expected=m) for m in modes]
    prior_peer=load_net(peer_baseline,side,device,expected='peer') if peer_baseline else None
    if any(('consensus' if m in candidate.CONSENSUS_MODES else 'single')!=test['peer_kind'] for m in modes):
        raise ValueError('Held peer evidence does not match the fitted model contract')
    old_features = torch.zeros((batch,5,CONFIG[side]['length']),device=device)
    names = ['raw','front_only','prior_spectral']
    if prior_peer is not None:names.append('single_peer_reference')
    for mode in modes:
        names += [mode,mode+'_noise_only'] if mode in candidate.ACTION_MODES else [mode]
    estimates=[]
    for start in range(0,len(test['index']),batch):
        part = slice(start,start+batch)
        y,d,h,s,p,q = (fields[k][part] for k in INPUTS)
        output_waves = [y,y+d,old(y,d,h,s,old_features[:len(y)])]
        if prior_peer is not None:
            output_waves.append(prior_peer(y,d,h,s,fields['single_peer'][part],fields['single_trust'][part])[0])
        for net in networks:
            full,noise,_ = net(y,d,h,s,p,q)
            output_waves.extend((full,noise) if net.mode in candidate.ACTION_MODES else (full,))
        estimates.append(np_complex(torch.stack(output_waves,dim=1)))
    bench.save_npz(output,**{k:test[k] for k in ('side','index','scene','group')},
                   methods=names,waves=np.concatenate(estimates))
    print('BLIND_IQ_FROZEN',side,len(test['index']),names,flush=True)


def score(side,root,pred,output):
    result = bench.load_npz(pred)
    idx = np.unique(result['index']); n=len(idx)
    if (str(result['side']) != side or not np.array_equal(result['index'],np.repeat(idx,7))
            or not np.array_equal(result['scene'],np.tile(np.arange(7),n)) or not np.isfinite(result['waves']).all()):
        raise ValueError('Independent scorer requires full source seven-view predictions')
    target = bench.load_npz(root/'truth.npz')
    identical(result,target,('side','index','scene','group'))
    waves, z, x = result['waves'],target['z'],target['x']
    clean = result['scene']==0
    groups = result['group'][clean]

    def residual(out,expected):
        p = lambda a: (np.abs(a)**2).mean(-1)
        return p(out-expected[:,None]) / p(out[:,0]-expected).clip(1e-9)[:,None]

    def summarize(points):
        names=result['methods'].tolist()
        readout=dict(zip(names, [dict(error=float(points[~clean,i].mean()),
            gain_vs_previous=bench.paired((points[~clean,2]-points[~clean,i]).reshape(n,6).mean(1),groups),
            scenes={scene: float(points[result['scene']==k,i].mean()) for k,scene in enumerate(bench.SCENES)})
                             for i in range(len(result['methods']))],strict=True))
        if 'single_peer_reference' in names:
            ref=names.index('single_peer_reference')
            for i,name in enumerate(names):
                readout[name]['gain_vs_single_peer']=bench.paired((points[~clean,ref]-points[~clean,i]).reshape(n,6).mean(1),groups)
        return readout

    data=dict(side=side,packets=n,noise=summarize(residual(waves,z)),ground=summarize(residual(waves,x)),
              clean_changed={m:int(np.any(waves[clean,i]!=waves[clean,0],axis=1).sum())
                             for i,m in enumerate(result['methods'].tolist())})
    if side=='lora':
        data['w24_noise']=summarize(residual(np.stack([bench.w24_center_readout(waves[:,i])
                                                      for i in range(waves.shape[1])],1),bench.w24_center_readout(z)))
    bench.write_json(output,data)
    print('INDEPENDENT_IQ_SCORE_COMPLETE',side,n,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('pack','test-pack','prepare','train','predict','score'))
    p.add_argument('side',choices=CONFIG)
    p.add_argument('root',type=Path)
    for key in ('first','second','baseline','output','pred','source','front','policy','models','exclude-test','peer-baseline'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--mode',choices=(*candidate.MODES,*candidate.CONSENSUS_MODES))
    p.add_argument('--modes',nargs='+',choices=(*candidate.MODES,*candidate.CONSENSUS_MODES),default=list(candidate.MODES))
    p.add_argument('--peer-kind',choices=('single','consensus'),default='single')
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=720)
    p.add_argument('--batch',type=int,default=10)
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--seed',type=int,default=MODEL_SEED)
    a=p.parse_args()
    if a.stage=='pack':
        pack(a.side,a.first,a.second,a.root)
    elif a.stage=='test-pack':
        test_pack(a.side,a.source,a.front,a.policy,a.first,a.second,a.root,a.peer_kind,a.exclude_test)
    elif a.stage=='prepare':
        features(a.root,a.side,('fit','val'),a.peer_kind)
    elif a.stage=='train':
        train(a.side,a.mode,a.root,a.output,a.device,a.steps,a.batch,a.width,a.seed)
    elif a.stage=='predict':
        predict(a.side,a.root,a.output,a.models,a.baseline,a.device,a.batch,a.modes,a.peer_baseline)
    else:
        score(a.side,a.root,a.pred,a.output)


if __name__=='__main__':
    main()
