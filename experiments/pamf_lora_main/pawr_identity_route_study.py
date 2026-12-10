"""Fit identity-preservation selectors on disjoint, within-source practical pairings."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import packet_same_domain_dual as dual
from . import pawr_branch_selection as base
from . import pawr_branch_selection_study as study
from . import pawr_compression as compact
from . import pawr_identity_route as route
from . import observation_gain_exact_source_v_probe as replay


PAWR_PARENT=compact.TEACHER_RUN
ROUTE_PARENT='20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r02'
EXPOSED_FRESH='20261210-phase1-pawr-action-distill-lora-wisig-s2026121193-r01'
SEED=2026121241
FRESH_SEED=2026121247
STEPS=1200
PANELS=('panel0','panel1','fresh')
BRANCHES=('dura','mix25','mix50','mix75','real_gain')
NAMES=('native_baseline','fixed_pawr',*BRANCHES,*route.MODES)


def source_views(project, side, bank, physical):
    groups=bank['source_group_rows']
    ids=bank['physical_u_rows']
    clean=bank['clean'][physical.tolist()]
    rng=np.random.default_rng(SEED)
    first=rng.permutation(np.resize(np.arange(3),len(physical)))
    names=dual.bench.SCENES
    simulator=None
    if side=='wisig':
        simulator=replay.archive_channel(project/'releases'/replay.WISIG_GENERATOR/'code'/'leo_practical'/'channel.py')
    yield clean
    for offset in (1,4):
        rows=[]
        for j,i in enumerate(physical.tolist()):
            packet=np.asarray(clean[j].tolist(),dtype=np.complex64)
            session='source-u-'+str(int(groups[i]))
            env=names[first[j]+offset]
            if side=='wisig':
                y,_=replay.replay_wisig(packet,session,'fit','route-u-'+str(ids[i]),env,simulator)
            else:
                y,_=replay.replay_lora(packet,session,int(i)+10_000_000,env)
            rows.append(np.asarray(y,dtype=np.complex64))
        yield dual.io.arr_tensor(np.stack(rows),'cpu')


@torch.no_grad()
def cache(project, side, paths, reader, bank, ids, batch):
    clean=bank['clean'][ids.tolist()]
    ref=torch.cat([reader(x.cuda()) for x in clean.split(batch)])
    if not bool(ref.isfinite().all()):
        raise ValueError('Source teacher clean pseudo-distribution invalid')
    results=[]
    for view, received in enumerate(source_views(project,side,bank,ids)):
        for start in range(0,len(ids),batch):
            y=received[start:start+batch].cuda()
            p,m=paths(y)
            z=route.grid(p)
            f,_,_=base.evidence(y,z,route.grid(m))
            scores=torch.stack([reader(z[:,j]) for j in range(len(BRANCHES))],1)
            soft,loss,weight,hit=route.teacher_values(ref[start:start+batch],scores)
            if not all(bool(x.isfinite().all()) for x in (f,soft,loss,weight)):
                raise ValueError('Teacher IQ cache contains nonfinite values')
            results.append(tuple(x.cpu() for x in (f,soft,loss,weight,hit)))
        print('PAWR_IDENTITY_SOURCE_VIEW',side,len(ids),view,flush=True)
    return tuple(torch.cat(x) for x in zip(*results,strict=True))


def fit(project,side,out,batch):
    torch.manual_seed(SEED)
    ref=project/'runs'/ROUTE_PARENT/side/'routing.pt'
    declared,paths,_=study.load_bundle(project,ref)
    if declared!=side:
        raise ValueError('Source teacher and independently trained branches must use the same domain')
    reader=dual.identity.reader(project,side)
    with torch.no_grad():
        probe=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
        p,m=paths(probe)
        z=route.grid(p)
        scores=reader(z[:,2])
        f,_,_=base.evidence(probe,z,route.grid(m))
        back,_,_=base.evidence(probe,z.flip(1),route.grid(m).flip(1))
        torch.testing.assert_close(f.flip(1),back,rtol=1e-5,atol=2e-6)
        if not bool(scores.isfinite().all()) or not bool(f.isfinite().all()):
            raise ValueError('Actual frozen-weight no-query smoke failed')
    print('PAWR_IDENTITY_NO_QUERY_PASS',side,flush=True)
    bank,train,hold=compact.source(project,side)
    start=time.perf_counter()
    train_cache=cache(project,side,paths,reader,bank,train,batch)
    hold_cache=cache(project,side,paths,reader,bank,hold,batch)
    clean=train_cache[3][:len(train)]
    hit=train_cache[-1]
    notes=dict(source=side,fit_physical=len(train),hold_physical=len(hold),train_examples=len(hit),
               teacher_inferences=(len(train)+len(hold))*(1+3*len(BRANCHES)),
               clean_mean_weight=float(clean.mean()),distinct_endpoints=int((hit[:,0]!=hit[:,-1]).sum()),
               generation_and_teacher_seconds=time.perf_counter()-start)
    del reader, bank
    trained={}
    metrics={}
    for k,which,index in (('kl_rank',route.EDGES,1),('identity_rank',route.EDGES,2),
                           ('mix_rank',tuple(range(len(BRANCHES))),2)):
        torch.manual_seed(SEED)
        gate=base.SharedRanker().cuda()
        opt=torch.optim.AdamW(gate.parameters(),lr=.00045,weight_decay=.001)
        for step in range(1,STEPS+1):
            ix=torch.randint(len(train_cache[0]),(48,)).tolist()
            f=train_cache[0][ix][:,which].cuda()
            cost=train_cache[index][ix][:,which].cuda()
            w=train_cache[3][ix].cuda()
            h=train_cache[4][ix][:,which].cuda()
            loss=route.rank_loss(gate,f,cost,w,h)
            norm=dual.step_update(loss,opt,list(gate.parameters()))
            opt.step()
            if step in (1,400,800,STEPS):
                print('PAWR_IDENTITY_FIT',side,k,step,float(loss.detach()),float(norm),flush=True)
        with torch.no_grad():
            chosen=[]
            for rows in hold_cache[0][:,which].split(64):
                chosen.append(gate(rows.cuda()).argmin(1).cpu())
            chosen=torch.cat(chosen)
            h=hold_cache[4][:,which]
            identity=h.gather(1,chosen[:,None]).squeeze(1)
            metrics[k]=dict(teacher_agreement=int(identity.sum()),example_count=len(h),
                            teacher_oracle=int(h.any(1).sum()))
        trained[k]=gate.state_dict()
    compact.save(out/'identity_routing.pt',dict(side=side,steps=STEPS,paths=paths.state_dict(),gates=trained))
    dual.bench.write_json(out/'source_train.json',dict(profile=notes,hold_monitor=metrics,
                             finished_seconds=time.perf_counter()-start))
    print('PAWR_IDENTITY_FIT_FROZEN',side,metrics,flush=True)


def fresh_selection(project,side):
    # The selected IDs are additional to all directly comparable archived panels.
    exposed=[dual.retained_panel(project,side,i)[1] for i in (0,1)]
    exposed.append(dual.bench.load_npz(project/'runs'/EXPOSED_FRESH/side/'fresh'/'manifest.npz')['ids'])
    excluded=np.concatenate(exposed)
    ids,rx,day=dual.previous.old.panel(project,side,seed=FRESH_SEED,exclude=excluded)
    rng=np.random.default_rng(FRESH_SEED+1)
    chosen=np.sort(np.concatenate([rng.choice(np.flatnonzero(rx==k),60,replace=False) for k in np.unique(rx)]))
    if len(chosen)!=300 or np.isin(ids[chosen],excluded).any():
        raise ValueError('Independent source-V selection must be disjoint from reference panels')
    return ids[chosen],rx[chosen],day[chosen]


def prepare(project,side,root):
    ids,rx,day=fresh_selection(project,side)
    dual.previous.old.prepare(project,side,root/side/'fresh',selection=(ids,rx,day))
    dual.bench.save_npz(root/side/'fresh'/'manifest.npz',side=side,ids=ids,rx=rx,day=day)
    print('PAWR_IDENTITY_FRESH_SOURCE_READY',side,flush=True)


def load(project, path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    if d['side'] not in ('wisig','lora') or d['steps']!=STEPS:
        raise ValueError('Identity routing requires a complete single-source bundle')
    paths=study.load_paths(project,d['side'])
    paths.load_state_dict(d['paths'],strict=True)
    gates=[]
    for k in route.MODES[:3]:
        m=base.SharedRanker().cuda().eval().requires_grad_(False)
        m.load_state_dict(d['gates'][k],strict=True)
        gates.append(m)
    return d['side'],paths,gates


def panel(project,test,root,which):
    if which=='fresh':
        folder=root/test/'fresh'
        d=dual.bench.load_npz(folder/'manifest.npz')
        if str(d['side'])!=test or len(d['ids'])!=300 or len(np.unique(d['ids']))!=300:
            raise ValueError('Independent source-V manifest invalid')
        return folder,d['ids'],d['rx'],d['day'],None,None,None
    return study.panel(project,test,int(which[-1]))


@torch.no_grad()
def predict(project,source,test,root,out,batch,which):
    # Cross-domain evaluation isolates the WiSig reader's legacy import order.
    f=dual.identity.reader(project,test) if source=='lora' and test=='wisig' else None
    trained,paths,rankers=load(project,root/source/'identity_routing.pt')
    if trained!=source:
        raise ValueError('A fixed bundle from the expected single source is required')
    if f is None:
        f=dual.identity.reader(project,test)
    folder,ids,rx,day,prior,d_frozen,g_frozen=panel(project,test,root,which)
    if which=='fresh' and source==test:
        control,amp,dose,threshold=compact.teacher(project,source)
    predicted,action,reference=[],[],[]
    for i,scene in enumerate(dual.bench.SCENES):
        w=dual.bench.load_npz(folder/f'{scene}.npz')
        if (str(w['side'])!=test or str(w['scene'])!=scene or any(
                not np.array_equal(w[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Prediction source panel changed')
        preds, choices, refs=[],[],[]
        for start in range(0,len(ids),batch):
            y=dual.io.arr_tensor(w['raw'][start:start+batch],'cuda:0')
            p,mids=paths(y)
            candidates=route.grid(p)
            features,_,_=base.evidence(y,candidates,route.grid(mids))
            k=route.choices(*rankers,features,candidates)
            logits=[f(candidates[:,j]) for j in range(len(BRANCHES))]
            if not all(x.shape==(len(y),dual.identity.CLASSES_PER_SIDE[test]) and bool(x.isfinite().all()) for x in logits):
                raise ValueError('Frozen receiver head produced invalid data')
            labels=torch.stack([v.argmax(1) for v in logits],1)
            if i==0 and start==0:
                torch.testing.assert_close(f(base.selected_iq(candidates,k[:,2])).argmax(1),
                                           labels.gather(1,k[:,2:3]).squeeze(1),rtol=0,atol=0)
            preds.append(np.asarray(torch.cat((labels,labels.gather(1,k)),1).T.tolist(),dtype=np.int16))
            choices.append(np.asarray(k.T.tolist(),dtype=np.int8))
            if which=='fresh' and source==test:
                main=0 if test=='wisig' else len(BRANCHES)-1
                # Only for replaying the previously frozen native control. The
                # candidate selector never uses this evaluator's identity.
                original=compact.forward(control,amp,dose,threshold,y)
                reference_labels=torch.stack((labels[:,main],f(original).argmax(1)),0)
                refs.append(np.asarray(reference_labels.tolist(),dtype=np.int16))
        pnp=np.concatenate(preds,axis=1)
        if prior is not None and source==test and not np.array_equal(pnp[[0,4]],np.stack((d_frozen[i],g_frozen[i]))):
            raise ValueError('The original same-side two branch references lost exact replay')
        predicted.append(pnp)
        action.append(np.concatenate(choices,axis=1))
        if refs:
            reference.append(np.concatenate(refs,axis=-1))
        print('PAWR_IDENTITY_PREDICTED',source,test,which,scene,len(ids),flush=True)
    dual.bench.save_npz(out/f'{which}.npz',source=source,test=test,panel=which,ids=ids,rx=rx,day=day,
        views=dual.bench.SCENES,modes=(*BRANCHES,*route.MODES),predictions=np.stack(predicted),
        choice=np.stack(action),fresh_native=np.stack(reference) if reference else np.empty((0,0),dtype=np.int16))
    print('PAWR_IDENTITY_PREDICTIONS_FROZEN',source,test,which,flush=True)

def summary(correct, selected, rx):
    mask=np.ones_like(correct[1:,0])
    pair=dual.packet.pair_summary
    scores={}
    for i,k in enumerate(NAMES):
        sample=correct[:,i]
        row=dict(correct=sample.sum(-1).tolist(),
            native=pair(sample[1:],correct[1:,0],mask,rx),
            pawr=pair(sample[1:],correct[1:,1],mask,rx),
            low_urban=pair(sample[-1:],correct[-1:,0],mask[-1:],rx))
        if i>=2+len(BRANCHES):
            which=selected[1:,i-2-len(BRANCHES)]
            row['chosen']=np.bincount(which.ravel(),minlength=len(BRANCHES)).tolist()
        scores[k]=row
    any_pair=correct[:,2]|correct[:,2+len(BRANCHES)-1]
    any_grid=correct[:,2:2+len(BRANCHES)].any(1)
    return dict(rows=scores,oracle_pair=any_pair.sum(-1).tolist(),oracle_grid=any_grid.sum(-1).tolist())


def score(project,source,test,root,out):
    records=[]
    for which in PANELS:
        _,ids,rx,day,prior,d,g=panel(project,test,root,which)
        trace=dual.bench.load_npz(out/f'{which}.npz')
        p,k=trace['predictions'],trace['choice']
        if (str(trace['source'])!=source or str(trace['test'])!=test or str(trace['panel'])!=which or
                tuple(trace['views'])!=dual.bench.SCENES or tuple(trace['modes'])!=(*BRANCHES,*route.MODES) or
                p.shape!=(7,len(BRANCHES)+len(route.MODES),len(ids)) or
                k.shape!=(7,len(route.MODES),len(ids)) or k.min()<0 or k.max()>=len(BRANCHES) or
                p.min()<0 or p.max()>=dual.identity.CLASSES_PER_SIDE[test] or
                any(not np.array_equal(trace[n],v) for n,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)) or
                not np.array_equal(p[:,len(BRANCHES):],np.take_along_axis(p[:,:len(BRANCHES)],k,axis=1))):
            raise ValueError('Both paths must predict all source V packets before truth access')
        if which=='fresh':
            reference=dual.bench.load_npz(root/test/test/'fresh.npz')
            archived=reference['fresh_native']
            actual=reference['predictions']
            if (str(reference['source'])!=test or str(reference['test'])!=test or archived.shape!=(7,2,len(ids)) or
                    actual.shape!=(7,len(BRANCHES)+len(route.MODES),len(ids)) or
                    tuple(reference['modes'])!=(*BRANCHES,*route.MODES) or
                    any(not np.array_equal(reference[n],v) for n,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
                raise ValueError('New source-V native control has a different packet manifest')
            native_idx=0 if test=='wisig' else len(BRANCHES)-1
            prior=np.stack((actual[:,native_idx],archived[:,1]),axis=1)
        if any(np.intersect1d(ids,a[0]).size for a in records):
            raise ValueError('A source panel overlaps another validation panel')
        records.append((ids,rx,k,np.concatenate((prior,p),axis=1)))
    rows=[]
    for ids,rx,k,p in records:
        labels=dual.identity.source_truth(project,test,ids,rx)
        rows.append((p==labels[None,None,:],k,rx))
    def merge(seq):
        return summary(*(np.concatenate(z,axis=-1) for z in zip(*seq,strict=True)))
    dual.bench.write_json(out/'combined.json',dict(source=source,test=test,views=dual.bench.SCENES,
         old=merge(rows[:2]),fresh=merge(rows[2:]),results=merge(rows),panels=[merge([r]) for r in rows]))
    print('PAWR_IDENTITY_SOURCE_TRUTH_LAST',source,test,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit','prepare','predict','score'))
    p.add_argument('source',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--test',choices=('wisig','lora'))
    p.add_argument('--panel',choices=PANELS)
    p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    if a.stage=='fit':
        fit(a.project,a.source,a.root/a.source,a.batch)
    elif a.stage=='prepare':
        prepare(a.project,a.source,a.root)
    else:
        dest=a.root/a.source/a.test
        if a.stage=='predict':
            predict(a.project,a.source,a.test,a.root,dest,a.batch,a.panel)
        else:
            score(a.project,a.source,a.test,a.root,dest)


if __name__=='__main__':
    main()
