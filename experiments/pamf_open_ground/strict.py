"""Strict source-only transmitter and receiver holdout, including backbone initialization."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import virtual, gap, competition, phasefix, calibration, prefix, head, relations, directions
from .metrics import threshold
from .model import FOLDS, Fingerprint, objective
from .scratch import build_model
from .source import SEED, STEPS, ground_context, require, source_rows, simulate, write
from .worker import episodes, extract, tensor, array, SCENES

EPOCHS = 20


def plan(epoch):
    """Every L record exactly once; paired domains differ on both receiver and day."""
    rng = np.random.default_rng(SEED+100+epoch)
    order = np.stack([[rng.permutation(70) for _ in range(4)] for _ in range(12)])
    shift = int(rng.integers(1,4))
    delta = int(rng.integers(1,3))
    for d in rng.permutation(12):
        e = ((d//3+shift)%4)*3 + (d%3+delta)%3
        for i,j in ((0,12),(12,24),(24,35)):
            yield d,e,order[d,:,i:j],order[e,:,35+i:35+j]


MULTIRX = ('realrx','proxyrx','jointrx','laterx')


def mixed_plan(epoch,real_mix):
    # The opposite half of a pair has disjoint RXs, even for a shift of two.
    tasks=list(plan(epoch))
    lookup={(d,step%3):(e,i,j) for step,(d,e,i,j) in enumerate(tasks)}
    for step,(d,e,i,j) in enumerate(tasks):
        xor=1 if (d//3-e//3)%4==2 else 2
        twin=(d//3^xor)*3+d%3
        other,u,v=lookup[twin,step%3]
        require(len({d//3,e//3,twin//3,other//3})==4 and e%3==other%3,'RX pairing')
        def switch(domain,partner,left,right):
            keep=np.arange(left.shape[-1])%2==0 if real_mix else np.ones(left.shape[-1],dtype=bool)
            return np.where(keep,domain,partner),np.where(keep,left,right)
        yield d,e,(twin,other),switch(d,twin,i,u),switch(e,other,j,v)


def fold_ids(order,held):
    require(tuple(held) in ((0,1),(2,3),(4,5)) and order.shape==(15,6,70),'Wrong scratch fold')
    train = [i for i in range(6) if i not in held]
    ix = order[:12,train,:]
    require(len(np.unique(ix))==3360,'Overlapping source IDs')
    return train,ix


def augment(x, mode, generator):
    if mode in ('ce','pair'):
        return x
    # Common random numbers across the factorial arms.
    angle = 2*torch.pi*torch.rand((len(x),1),device=x.device,generator=generator)
    noise = torch.randn(x.shape,device=x.device,generator=generator)
    if mode in ('phase','both'):
        a,b = x.unbind(1)
        x = torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),1)
    if mode in ('noise','both'):
        rms = x.square().sum(1,keepdim=True).mean(2,keepdim=True).sqrt()
        x = x+.05*rms*noise
    return x


DETERMINISTIC = dict(detband='realband',detpair='pair',detcross='crossband',detce='crossce')


def evaluation_features(reader,batch):
    # Use the current reader and current step's training observations. Keep autograd on.
    reader.eval()
    try:
        return reader.features(batch)
    finally:
        reader.train()


def fit(reader,x,mode,row,out):
    compete = mode if mode in competition.MODES else None
    paired = mode if mode in phasefix.TRAIN_ONLY else None
    multi = mode if mode in MULTIRX else None
    floor = mode if mode in calibration.MODES else None
    family = 'kinrand' if compete or paired or multi or floor else mode if mode in virtual.FAMILY else None
    if family:
        mode = 'detce'
    dual = mode if mode in gap.DUAL else None
    if dual:
        mode = 'detce'
    inference_geometry = mode in DETERMINISTIC
    mode = DETERMINISTIC.get(mode,mode)
    kind = 'physics' if mode in gap.MODES and mode!='realband' else mode
    bank = virtual.Bank(x,family or kind) if kind in virtual.MODES else None
    if paired:
        aligner=phasefix.Canonical(torch.nn.Identity(),'bothfix').to(x.device)
    generator = torch.Generator(device=x.device).manual_seed(SEED+200)
    opt = torch.optim.AdamW(reader.parameters(),lr=.0003,weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS*36)
    tx = torch.arange(4,device=x.device)
    history = []
    if floor in prefix.MODES and row!=prefix.parent(row):
        history=prefix.restore(out,reader,opt,sched,bank)
    reader.train()
    for epoch in range(len(history),EPOCHS):
        seen,correct = 0,0
        aux = torch.zeros(2,device=x.device)
        alignment = torch.zeros(4,device=x.device)
        view_stats = torch.zeros(3,device=x.device)
        paired_stats = torch.zeros(6,device=x.device)
        anchor=history[9]['episode_tau'] if floor in calibration.FIXED+prefix.MODES and epoch>=10 else None
        head_stats = torch.zeros(9 if floor in prefix.DIRECTIONS else 3 if floor in prefix.VARIANTS else 6 if floor in prefix.DRIFT else 4,device=x.device)
        floor_stats = torch.zeros(6,device=x.device)
        competition_stats = torch.zeros(4,device=x.device)
        sums = torch.zeros(3,device=x.device)
        mix_real=multi in ('realrx','jointrx') or (multi=='laterx' and epoch>=10)
        mix_proxy=multi in ('proxyrx','jointrx') or (multi=='laterx' and epoch>=10)
        batches=mixed_plan(epoch,mix_real) if multi else (
            (d,e,None,(d,i),(e,j)) for d,e,i,j in plan(epoch))
        for d,e,partners,(left,i),(right,j) in batches:
            a=x[tensor(left) if multi else left,tx[:,None],tensor(i)]
            b=x[tensor(right) if multi else right,tx[:,None],tensor(j)]
            batch = torch.stack((a,b)).reshape(-1,2,256)
            y = tx.repeat_interleave(i.shape[-1]).repeat(2)
            opt.zero_grad(set_to_none=True)
            if bank is not None:
                inputs = torch.cat([batch,bank.batch(d,e,partners if mix_proxy else None)])
                combined = reader.features(inputs)
                z = combined[:len(batch)]
                aux_loss,aux_acc = virtual.identity_loss(combined[len(batch):])
                aux += torch.stack([aux_loss.detach(),aux_acc.detach()])
            else:
                inputs = augment(batch,mode,generator)
                z = reader.features(inputs)
            logits = reader.classify_features(z)
            ce = F.cross_entropy(logits,y)
            if inference_geometry:
                if dual:
                    training_batch = combined
                if floor in prefix.LAYERS:
                    actual,sig,pa=relations.capture(reader,inputs,evaluation_features)
                elif compete:
                    actual,sig = competition.capture(reader,inputs,evaluation_features)
                else:
                    actual = evaluation_features(reader,inputs)
                with torch.no_grad():
                    arm = 'crossband' if bank is not None else 'realband'
                    _,first = gap.penalty(z,combined[len(batch):] if bank is not None else None,arm)
                    _,second = gap.penalty(actual[:len(batch)],actual[len(batch):] if bank is not None else None,arm)
                    paired_stats += torch.cat((first[1:],second[1:]))
                z = actual[:len(batch)]
                if bank is not None:
                    combined = actual
            ref,probe = F.normalize(z,dim=-1).reshape(2,4,-1,160)
            def match(s,q):
                scores = q @ F.normalize(s.mean(1),dim=-1).T
                return F.cross_entropy(12*scores.flatten(0,1),tx.repeat_interleave(q.shape[1]))
            pair = .5*(match(ref,probe)+match(probe,ref))
            loss = ce+.5*pair if mode=='pair' else ce
            if paired:
                corrected=evaluation_features(reader,aligner.correct(inputs))
                extra,summary,details=phasefix.relation(actual,corrected,len(batch),paired)
                loss = loss+extra
                alignment += summary
                view_stats += details
            elif dual:
                extra,summary = gap.combine(training_batch,actual,len(batch),dual,epoch)
                loss = loss+extra
                alignment += summary
            elif mode in gap.MODES:
                extra,summary = gap.penalty(z,combined[len(batch):] if bank is not None else None,mode)
                loss = loss+extra
                alignment += summary
            elif bank is not None and mode!='mix':
                loss = loss+.25*aux_loss
            if compete:
                penalty,logs=competition.objective(actual,sig,len(batch),compete)
                loss = loss+.125*penalty
                competition_stats += logs
            if floor:
                penalty,logs=calibration.floor_loss(actual,len(batch),floor,epoch,anchor)
                loss=loss+.125*penalty
                floor_stats += logs
            if floor in prefix.VARIANTS:
                fn=directions.penalty if floor in prefix.DIRECTIONS else relations.dispersion
                extra,logs=fn(actual,sig,pa,len(y),floor)
                if extra is not None and epoch>=10:
                    loss=loss+.125*extra
                head_stats+=logs
            elif floor in prefix.LAYERS:
                extra,logs=relations.penalty(actual,sig,pa,len(y),floor)
                if extra is not None and epoch>=10:
                    loss=loss+.25*extra
                head_stats+=logs
            elif floor in prefix.HEADS:
                reader.eval()
                try:
                    if floor in prefix.DRIFT:
                        extra,logs=head.shifted_penalty(reader.classify_features,actual,y,floor)
                    else:
                        extra,logs=head.penalty(reader.classify_features(actual),y,floor)
                finally:
                    reader.train()
                if extra is not None and epoch>=10:
                    loss=loss+.025*extra
                head_stats+=logs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            sums += torch.stack([loss,ce,pair]).detach()*len(y)
            correct += int((logits.detach().argmax(1)==y).sum())
            seen += len(y)
        require(seen==3360,'Incomplete epoch')
        total,ce_mean,pair_mean = (sums/seen).tolist()
        history.append(dict(epoch=epoch+1,accuracy=correct/seen,loss=total,ce=ce_mean,pair=pair_mean))
        if inference_geometry:
            history[-1].update(dict(zip(('train_g','train_b','train_in_band','eval_g','eval_b','eval_in_band'),
                                         (paired_stats/36).tolist())))
            history[-1].update(extra=None,genuine=None,impostor=None,unique=None,
                               virtual_records=0,virtual_accuracy=None,virtual_loss=None)
        if floor:
            history[-1].update(anchor=anchor)
            history[-1].update(dict(zip(('episode_tau','real_penalty','proxy_penalty','unique_real',
                                         'unique_proxy','floor_penalty'),(floor_stats/36).tolist())))
        if floor in prefix.HEADS:
            names=(('keep_cost','cap_cost','proxy_p95','known_correct_p95') if floor in prefix.ODDS else
                   ('uniform_gap','rank_cost','proxy_max_probability','real_true_logit'))
            if floor in prefix.DRIFT:
                names=('keep_cost','uniform_gap','known_correct_p95','moved_p95','moved_correct','drift_cost')
            if floor in prefix.LAYERS:
                names=('sig_distance','pa_distance','proxy_distance','cross_distance')
            if floor in prefix.VARIANTS:
                names=('drift_native','drift_sig','drift_pa')
            if floor in prefix.DIRECTIONS:
                names=[k+'_'+v for k in ('native','sig','pa') for v in ('shared','specific','total')]
            history[-1].update(dict(zip(names,(head_stats/36).tolist())))
        if multi:
            history[-1].update(mix_real=mix_real,mix_proxy=mix_proxy)
        if paired:
            history[-1].update(dict(zip(('view_distance','pair_distance','match_loss'),
                                         (view_stats/36).tolist())))
        if compete:
            history[-1].update(dict(zip(('ratio_native','ratio_sig','wins_native','wins_sig'),
                                        (competition_stats/36).tolist())))
        if mode in gap.MODES:
            history[-1].update(dict(zip(('extra','genuine','impostor','unique'),(alignment/36).tolist())))
            history[-1].update(virtual_records=0,virtual_accuracy=None,virtual_loss=None)
        if bank is not None:
            history[-1].update(virtual_loss=float(aux[0]/36),virtual_accuracy=float(aux[1]/36),
                               virtual_records=864)
        if floor in prefix.MODES and row==prefix.parent(row) and epoch==9:
            prefix.save(out,reader,opt,sched,bank,history)
        print('STRICT_EPOCH',row,epoch+1,round(ce_mean,5),round(correct/seen,5),flush=True)
    if bank is not None:
        require(np.all(bank.draws==120),'Wrong virtual exposure')
        history[-1].update(virtual_stats=dict(bank.stats,episodes_per_device=120))
    return history


def fit_map(mode,parts,z,dest):
    torch.manual_seed(SEED)
    net = Fingerprint(mode).cuda()
    data = torch.cat([parts,F.normalize(z,dim=-1)],-1).reshape(12,4,70,-1)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS)
    tx = torch.arange(4,device=z.device)[:,None]
    trace = []
    for step,(d,e,i,j,parents) in enumerate(episodes(4,12),1):
        opt.zero_grad(set_to_none=True)
        views = torch.stack((data[d,tx,tensor(i)],data[e,tx,tensor(j)]))
        loss,metric,risk = objective(net,views,mode,parents)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step==1 or step%105==0:
            trace.append(dict(step=step,loss=float(loss.detach()),metric=float(metric.detach()),
                              rank=float(risk.detach())))
    net.eval().requires_grad_(False)
    file = dest/(mode+'.pt')
    with file.open('xb') as f:
        torch.save(net.state_dict(),f)
    restored = Fingerprint(mode).cuda()
    restored.load_state_dict(torch.load(file,weights_only=True,map_location='cuda:0'))
    restored.eval().requires_grad_(False)
    require(torch.equal(net(data[0]),restored(data[0])),'Map reload changed output')
    return restored, trace


@torch.no_grad()
def embeddings(maps,parts,z):
    combined = torch.cat([parts,F.normalize(z,dim=-1)],-1)
    return dict(native=array(z),**{k:array(v(combined)) for k,v in maps.items()})


def run(row):
    mode,fold = row.split('_')
    require(mode in ('ce','pair','phase','noise','both')+virtual.MODES+gap.MODES+tuple(DETERMINISTIC)+gap.DUAL+virtual.FAMILY+competition.MODES+phasefix.MODES+phasefix.TRAIN_ONLY+MULTIRX+calibration.MODES and fold!='full','Invalid training scope')
    root = Path.cwd()
    out = root.parents[1]/'runs'/root.name.removesuffix('-release')/row
    out.mkdir()
    start = perf_counter()
    rt,c,files = ground_context(root.parents[1])
    x,order,_,_ = source_rows(files,c,'L_s')
    held = FOLDS[fold]
    seen,ix = fold_ids(order,held)
    train = tensor(x[ix])
    torch.manual_seed(SEED)
    reader = build_model(dict(base_release=rt['phase1_release'],frozen_sources=rt['frozen_sources']),SEED).cuda()
    if mode in phasefix.MODES:
        reader=phasefix.Canonical(reader,mode).cuda()
    torch.set_num_threads(1)
    sys.path.insert(0,str(root/'code'))
    reader.eval()
    with torch.no_grad():
        require(reader.classify_features(reader.features(train[0,0,:2])).shape==(2,4),'Scratch smoke')
    print('SCRATCH_SMOKE_PASS',row,os.getpid(),flush=True)
    history = fit(reader,train,'kinrand' if mode in phasefix.MODES else mode,row,out)
    reader.eval().requires_grad_(False)
    file = out/'source.pt'
    with file.open('xb') as f:
        torch.save(reader.state_dict(),f)
    reader.load_state_dict(torch.load(file,weights_only=True,map_location='cuda:0'),strict=True)
    parts,z,training_logits = extract(reader,x[ix.ravel()],True)
    print('CHECKPOINT_SMOKE_PASS',row,round(perf_counter()-start,2),flush=True)
    maps,loss = {},{}
    for variant in ('contract','contractv'):
        maps[variant],loss[variant] = fit_map(variant,parts,z,out)
    thresholds = {k:threshold(v.reshape(12,4,70,-1)) for k,v in embeddings(maps,parts,z).items()}
    calibration_stats=None
    if mode in calibration.MODES:
        extra,calibration_stats=calibration.training_thresholds(array(z).reshape(12,4,70,160),thresholds['native'])
        thresholds.update(extra)
    relation_state=None
    if mode in prefix.LAYERS:
        relation_state=relations.fit(parts,z,weighted=mode in prefix.VARIANTS)
        thresholds.update({k:threshold(v.reshape(12,4,70,-1))
                           for k,v in relations.encode(parts,z,relation_state).items()})
    direction_state=None
    if mode in prefix.DIRECTIONS:
        direction_state=directions.fit(parts,z)
        path=out/'directions.pt'
        with path.open('xb') as f:
            torch.save(direction_state,f)
        direction_state=torch.load(path,map_location='cuda:0',weights_only=True)
        relation_state['directions_bytes']=path.stat().st_size
        relation_state['gains']=[{k:state[k][1].tolist() for k in ('rx','keep')} for state in direction_state]
        weights=relation_state['weights']['within_mix']
        features=directions.encode(parts,z,direction_state,weights)
        thresholds.update({k:threshold(v.reshape(12,4,70,-1)) for k,v in features.items()})
    head_state=head.fit(array(training_logits).reshape(12,4,70,4)) if mode in prefix.HEADS else None
    write(out/'freeze.json',dict(row=row,seed=SEED,head_state=head_state,relation_state=relation_state,phase_mode=mode if mode in phasefix.MODES else None,
        trained=seen,held=held,rx_train=[1,3,4,6],rx_held=8,
        init='same_run_e10' if mode in prefix.MODES and row!=prefix.parent(row) else 'scratch',
        prefix_row=prefix.parent(row) if mode in prefix.MODES else None,
        prior_checkpoint_reads=int(mode in prefix.MODES and row!=prefix.parent(row)),
        own_updates=360 if mode in prefix.MODES and row!=prefix.parent(row) else 720,
        observations=3360,epochs=EPOCHS,updates=EPOCHS*36,
        map_updates=STEPS,map_loss=loss,history=history,thresholds=thresholds,calibration_stats=calibration_stats,
        params=sum(p.numel() for p in reader.parameters()),weight_bytes=file.stat().st_size,
        train_s=perf_counter()-start,U_reads=0,target_reads=0))
    print('FROZEN',row,round(perf_counter()-start,2),flush=True)
    v,order,rx,day = source_rows(files,c,'V')
    records = []
    for scene in SCENES:
        count = 300 if scene=='clean' else 20
        ids = order[:,:,:count].ravel()
        iq = v[ids] if scene=='clean' else simulate(v,ids,rx,day,c['role_ids']['V'],scene)
        parts,z,logits = extract(reader,iq,True)
        fields = embeddings(maps,parts,z)
        if relation_state is not None:
            fields.update(relations.encode(parts,z,relation_state))
        if direction_state is not None:
            fields.update(directions.encode(parts,z,direction_state,weights))
        if mode in prefix.HEADS:
            fields['head_logits']=array(logits)
        with (out/(scene+'.npz')).open('xb') as f:
            np.savez(f,ids=np.asarray(c['role_ids']['V'])[ids],
                     pred=np.asarray(seen)[array(logits.argmax(1))],**fields)
        records.append([scene,len(ids)])
        print('SOURCE_PRED',row,scene,len(ids),round(perf_counter()-start,2),flush=True)
    write(out/'predicted.json',dict(row=row,views=records,validation_updates=0,default_logit_max_change=0.,
        seconds=perf_counter()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        peak_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(sys.argv[1])
