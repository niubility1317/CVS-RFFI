"""Fit source-only PAWR-Net branch rankings and evaluate fully frozen two-branch selection."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import packet_same_domain_dual as dual
from . import pawr_branch_selection as route
from . import pawr_compression as compression


NAMES = ('native_baseline','fixed_pawr','dura','real_gain','observation','iq_rank','shape_rank','guarded_shape')
SEED = 2026121217
STEPS = 1120


def load_paths(project, source):
    branches, _, _, _ = compression.teacher(project, source)
    return route.EqualPaths(branches).eval().requires_grad_(False)


@torch.no_grad()
def make_cache(paths, bank, rows, batch):
    y, x, n = compression.training_signals(bank, rows)
    packed = []
    for start in range(0, len(y), batch):
        ix = list(range(start,min(start+batch,len(y))))
        raw = y[ix].cuda()
        native, intermediate = paths(raw)
        features, change, residual = route.evidence(raw,native,intermediate)
        iq, shape = route.targets(raw,x[[i % n for i in ix]].cuda(),native)
        piece = (features,change,residual,iq,shape,route.waveform_order(native))
        if not all(bool(v.isfinite().all()) for v in piece):
            raise ValueError('Invalid source IQ evidence')
        packed.append(tuple(v.cpu() for v in piece))
    return tuple(torch.cat(z) for z in zip(*packed,strict=True))


def fit(project, source, out, batch):
    torch.manual_seed(SEED)
    paths = load_paths(project, source)
    with torch.no_grad():
        for length in (256,8192):
            y = torch.randn(2,length,dtype=torch.complex64,device='cuda:0')
            a,b = paths(y)
            if a.shape != (len(y),2,length) or not bool(a.isfinite().all()):
                raise ValueError('Both native paths must accept each supported length')
            f,e,r=route.evidence(y,a,b)
            g,_,_=route.evidence(y,a.flip(1),b.flip(1))
            torch.testing.assert_close(f.flip(1),g,rtol=1e-5,atol=1e-6)
    print('PAWR_ROUTE_REAL_CHECKPOINT_NO_QUERY_PASS',source,flush=True)
    bank, train, cal = compression.source(project,source)
    fit_data = make_cache(paths,bank,train,batch)
    check = make_cache(paths,bank,cal,batch)
    print('PAWR_ROUTE_PAIRED_CACHE',source,len(train),len(cal),flush=True)
    gates={}
    for k, target in (('iq_rank',3),('shape_rank',4)):
        torch.manual_seed(SEED)
        model = route.SharedRanker().cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.001)
        for step in range(1,STEPS+1):
            ids = torch.randint(len(fit_data[0]),(32,)).tolist()
            feat, wanted = fit_data[0][ids].cuda(), fit_data[target][ids].cuda()
            objective=route.loss(model,feat,wanted)
            norm=dual.step_update(objective,opt,list(model.parameters()))
            opt.step()
            if step in (1,320,640,STEPS):
                print('PAWR_ROUTE_FIT',source,k,step,float(objective.detach()),float(norm),flush=True)
        cutoff=0.
        if k=='shape_rank':
            f,e,r,_,z,tie=(v.cuda() for v in check)
            cutoff=route.threshold(model,f,e,r,z,tie)
        gates[k]=dict(state=model.state_dict(),cutoff=cutoff)
        print('PAWR_ROUTE_FROZEN',source,k,cutoff,flush=True)
    compression.save(out/'routing.pt',dict(side=source,steps=STEPS,paths=paths.state_dict(),gates=gates))


class PacketRecovery(torch.nn.Module):
    """One complete recovery checkpoint. No dataset tag or fixed main path in forward."""

    def __init__(self, paths, ranker, cutoff=0.):
        super().__init__()
        self.paths=paths
        self.ranker=ranker
        self.cutoff=cutoff

    def forward(self, y):
        branches,mid=self.paths(y)
        feat,change,residual=route.evidence(y,branches,mid)
        chosen=route.select(self.ranker(feat),change,residual,self.cutoff,route.waveform_order(branches))
        return route.selected_iq(branches,chosen)


def load_bundle(project, path):
    frozen=torch.load(path,weights_only=True,map_location='cpu')
    source=frozen['side']
    if source not in ('wisig','lora') or frozen['steps']!=STEPS:
        raise ValueError('Unexpected same-domain bundle')
    paths=load_paths(project,source)
    paths.load_state_dict(frozen['paths'],strict=True)
    rankers=[]
    for k in ('iq_rank','shape_rank'):
        saved=frozen['gates'][k]
        if not np.isfinite(saved['cutoff']):
            raise ValueError('Invalid frozen uncertainty threshold')
        model=route.SharedRanker().cuda().eval().requires_grad_(False)
        model.load_state_dict(saved['state'],strict=True)
        rankers.append((model,float(saved['cutoff'])))
    return source, paths, tuple(rankers)

def panel(project, test, index):
    path,ids,rx,day,prior=compression.original_panel(project,test,index)
    archive=dual.bench.load_npz(project/'runs'/compression.TEACHER_RUN/test/f'panel{index}'/'predictions.npz')
    other=archive['predictions'][:,dual.NAMES.index('other_branch')]
    d,g=(prior[:,0],other) if test=='wisig' else (other,prior[:,0])
    return path,ids,rx,day,prior,d,g


@torch.no_grad()
def predict(project,source,test,out,batch,index):
    # The WiSig recognition archive and LoRa recovery archive both publish a
    # refine_runner module. Resolve the WiSig evaluation closure before loading
    # LoRa's archive in this cross-domain-only evaluator.
    separate_reader = source=='lora' and test=='wisig'
    reader = dual.identity.reader(project,test) if separate_reader else None
    native_side,paths,((iq,_),(shape,guard))=load_bundle(project,out.parent/'routing.pt')
    if native_side!=source:
        raise ValueError('Evaluation loaded an unexpected source checkpoint')
    if reader is None:
        reader=dual.identity.reader(project,test)
    folder,ids,rx,day,prior,d_ref,g_ref=panel(project,test,index)
    all_pred, all_choice = [], []
    for si, scene in enumerate(dual.bench.SCENES):
        data=dual.bench.load_npz(folder/f'{scene}.npz')
        if (str(data['side'])!=test or str(data['scene'])!=scene or any(
                not np.array_equal(data[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Source validation cohort changed')
        pred, decisions=[],[]
        for i in range(0,len(ids),batch):
            y=dual.io.arr_tensor(data['raw'][i:i+batch],'cuda:0')
            branches,mids=paths(y)
            f,e,r=route.evidence(y,branches,mids)
            a,b=iq(f),shape(f)
            tie=route.waveform_order(branches)
            selected=torch.stack((route.choose_measured(e,r,tie),route.select(a,e,r,0.,tie),
                                  route.select(b,e,r,0.,tie),route.select(b,e,r,guard,tie)),1)
            logits=[reader(branches[:,k]) for k in (0,1)]
            if not all(p.shape==(len(y),dual.identity.CLASSES_PER_SIDE[test]) and
                       bool(p.isfinite().all()) for p in logits):
                raise ValueError('Fixed evaluation reader invalid')
            pair=torch.stack([p.argmax(1) for p in logits],1)
            pred.append(np.asarray(torch.cat((pair,pair.gather(1,selected)),1).T.tolist(),dtype=np.int16))
            decisions.append(np.asarray(selected.T.tolist(),dtype=np.int8))
            if si==0 and i==0:
                direct=reader(route.selected_iq(branches,selected[:,-1])).argmax(1)
                if not torch.equal(direct,pair.gather(1,selected[:,-1:]).squeeze(1)):
                    raise ValueError('Waveform selection and cached branch prediction disagree')
        b_pred=np.concatenate(pred,axis=1)
        if source==test and not np.array_equal(b_pred[:2],np.stack((d_ref[si],g_ref[si]))):
            disagreement=(b_pred[:2]!=np.stack((d_ref[si],g_ref[si]))).sum(1)
            raise ValueError(f'Native frozen branch replay changed: {test}/{index}/{scene}: {disagreement}')
        all_pred.append(np.concatenate((prior[si],b_pred),axis=0))
        all_choice.append(np.concatenate(decisions,axis=1))
        print('PAWR_ROUTE_SOURCE_PREDICTED',source,test,index,scene,len(ids),flush=True)
    dual.bench.save_npz(out/f'panel{index}.npz',source=source,test=test,panel=index,modes=NAMES,
        ids=ids,rx=rx,day=day,views=dual.bench.SCENES,predictions=np.stack(all_pred),
        choice=np.stack(all_choice))
    print('PAWR_ROUTE_SOURCE_FROZEN',source,test,index,flush=True)


def summarize(a, choice, rx):
    p = dual.packet.pair_summary
    eligible=np.ones_like(a[1:,0])
    d,g=a[:,2],a[:,3]
    full={}
    for i,name in enumerate(NAMES):
        b=a[:,i]
        row=dict(correct=b.sum(-1).tolist(),native=p(b[1:],a[1:,0],eligible,rx),
                 pawr=p(b[1:],a[1:,1],eligible,rx),dura=p(b[1:],d[1:],eligible,rx),
                 real_gain=p(b[1:],g[1:],eligible,rx))
        if i>=4:
            route_bit=choice[:,i-4]
            row.update(dura_selected=int((route_bit[1:]==0).sum()), gain_selected=int((route_bit[1:]==1).sum()),
                       clean_dura_selected=int((route_bit[0]==0).sum()),
                       gain_only_correct_selected=int((~d[1:]&g[1:]&(route_bit[1:]==1)).sum()),
                       dura_only_correct_selected=int((d[1:]&~g[1:]&(route_bit[1:]==0)).sum()))
        full[name]=row
    oracle=(d|g)
    return dict(rows=full,oracle=oracle.sum(-1).tolist(),dura_only=int((d[1:]&~g[1:]).sum()),
                gain_only=int((g[1:]&~d[1:]).sum()))


def score(project,source,test,out):
    worlds=[]
    for i in (0,1):
        _,ids,rx,day,prior,d,g=panel(project,test,i)
        a=dual.bench.load_npz(out/f'panel{i}.npz')
        pred,choice=a['predictions'],a['choice']
        if (str(a['source'])!=source or str(a['test'])!=test or int(a['panel'])!=i or
                tuple(a['modes'])!=NAMES or tuple(a['views'])!=dual.bench.SCENES or
                pred.shape!=(7,len(NAMES),len(ids)) or choice.shape!=(7,4,len(ids)) or
                pred.min()<0 or pred.max()>=dual.identity.CLASSES_PER_SIDE[test] or
                choice.min()<0 or choice.max()>1 or not np.array_equal(pred[:,:2],prior) or
                (source==test and not np.array_equal(pred[:,2:4],np.stack((d,g),1))) or
                any(not np.array_equal(a[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Both complete source predictions must freeze before truth')
        if not np.array_equal(pred[:,4:],np.where(choice==0,pred[:,2:3],pred[:,3:4])):
            raise ValueError('Recorded routing did not select one of the two candidate waves')
        worlds.append((ids,rx,choice,pred))
    if np.intersect1d(worlds[0][0],worlds[1][0]).size:
        raise ValueError('Source scoring panels overlap')
    truth=[pred==dual.identity.source_truth(project,test,ids,rx)[None,None,:]
           for ids,rx,_,pred in worlds]
    parts=[summarize(a,v[2],v[1]) for a,v in zip(truth,worlds,strict=True)]
    aggregate=summarize(np.concatenate(truth,axis=-1),np.concatenate([v[2] for v in worlds],axis=-1),
                         np.concatenate([v[1] for v in worlds]))
    dual.bench.write_json(out/'combined.json',dict(source=source,test=test,panels=parts,views=dual.bench.SCENES,
                          count=sum(len(v[0]) for v in worlds),results=aggregate))
    print('PAWR_ROUTE_CPU_TRUTH_LAST',source,test,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit','predict','score'))
    p.add_argument('source',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--test',choices=('wisig','lora'))
    p.add_argument('--panel',type=int,choices=(0,1))
    p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    if a.stage=='fit':
        fit(a.project,a.source,a.out,a.batch)
    elif a.stage=='predict':
        predict(a.project,a.source,a.test,a.out,a.batch,a.panel)
    else:
        score(a.project,a.source,a.test,a.out)


if __name__=='__main__':
    main()
