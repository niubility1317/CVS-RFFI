"""Native single-packet R267 verifier and independent R148 proposal adapter.

A deployment loads registered support states only. No cached query, mapping, date or
label enters the object. The full audit at the end of this file is a separate caller.
"""
from dataclasses import dataclass
from time import perf_counter
from pathlib import Path
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import require,read,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import STAGES,POSITION,FIRST,check,panel,original,published,support
from . import budget_blocks as blocks,budget_quotient as physical,budget_episode as episodic
from . import budget_replay as replay,budget_temporal as temporal,aligned_pagr as front
from .gallery import views as native_views

DETECTOR='20261230-phase2-osr-budget-wisig-s2026092701-r267'
PRIMARY='field_alignment'
ARMS=(PRIMARY,'r267_replay','without_physics','anchor_lr')


class Readout:
    """Same packet, one restoration, one C8 pass on each path."""
    def __init__(self,api,dev,batch,*,nomination_reader=None):
        self.api,self.dev,self.batch=api,dev,batch
        self.nomination_reader=nomination_reader

    def __call__(self,iq):
        reader,bridge,net,columns=self.dev
        rec=front.restore(net,iq,self.batch)
        pair=[]
        nominations=[]
        native=[]
        def encode(x,restored):
            f,extra=front.parent.encode(reader,x,'cuda:0',self.batch)
            # R148's PGT2_F route maps the restored samples through its raw
            # coordinate system. The verifier's two-path mapping is separate.
            mapped=bridge.transform(f,restored=False,old_columns=columns)
            pair.append(dict(mapped,observed_iq=iq))
            if self.nomination_reader is not None:
                # The optional OSR-only readout must not modify SCALR's native inputs.
                closed=self.api.dual.mapping(self.nomination_reader,bridge,None,columns,x,self.batch)
                nominations.append(dict(closed,observed_iq=iq))
            if not restored:
                native.append(native_views(f,f)[:,:8].reshape(len(x),-1))
            else:
                mapped=bridge.transform(f,restored=True,old_columns=columns)
            return mapped,f,extra
        descriptors=front.parent.extract(iq,rec,encode)
        require(len(pair)==2 and len(native)==1,'Unexpected encoding paths')
        fields=front.paired(iq,rec)
        raw=np.column_stack((native[0],iq.reshape(len(iq),512)))
        return (descriptors,fields,raw),self.api.protected.views(*pair),tuple(nominations or pair)


@dataclass(frozen=True)
class Level:
    snapshot: object
    blocks: tuple
    enrollment: object
    template: tuple
    parameters: tuple

    @classmethod
    def load(cls,paths,parent,folder,state,sid,gallery):
        n=len(state.names)
        ensemble=tuple(blocks.load_block(dest,n) for dest in paths)
        for b,(bank,_) in enumerate(ensemble):
            require(bank.names==state.names and tuple(np.array(state.ids)[blocks.block_ids(n,b)])==bank.ids,
                    'Wrong gallery block or support order')
        enrollment=episodic.Detector.load(parent/f'osr-{n}.npz',state.names,state.ids,gallery,POSITION)
        with np.load(folder/f'fields-{n}.npz',allow_pickle=False) as f:
            require(str(f['version'])==physical.VERSION and str(f['sid'])==sid and
                    tuple(f['names'])==state.names and tuple(f['ids'])==state.ids,'Wrong physical state')
            template=tuple(f[f'x{i}'] for i in range(4))
            parameters=tuple(f[f'w{i}'] for i in range(7))
        return cls(state,ensemble,enrollment,template,parameters)

    def score(self,tensors,v,field):
        table=np.stack([blocks.score_block(bank,history,*tensors) for bank,history in self.blocks],axis=2)
        g=episodic.evidence(v,self.enrollment.gallery).reshape(len(v[0]),len(self.snapshot.names),20,-1)
        episode=episodic.apply(episodic.fields(g)[0],self.enrollment.parameters[0])
        inc=physical.estimated(field,self.template,table,self.parameters)[:,0]
        raw=temporal.lower(table.sum(3))+np.tanh(episode[:,None]*.5)
        return np.stack((raw+np.tanh(inc[:,None]*.5),raw),axis=-1)


class Verifier:
    """Independent admittance. A witness cannot replace the name supplied by the caller."""
    def __init__(self):
        self.levels=[]
        self.names=self.ids=()

    def append(self,level):
        stage=level.snapshot
        index=len(self.levels)
        require(index<len(STAGES) and stage.width==STAGES[:index+1] and
                len(stage.names)==STAGES[index] and stage.names[:len(self.names)]==self.names and
                stage.ids[:len(self.ids)]==self.ids and len(set(stage.ids))==20*len(stage.names)==len(stage.ids)
                and len(set(stage.names))==len(stage.names),'Missing approval or changed registration')
        self.names,self.ids=stage.names,stage.ids
        self.levels.append(level)

    def scores(self,iq,tensors,v):
        require(self.levels and len(iq)==len(tensors[0])==len(v[0]),'Missing or unmatched readout')
        fields=physical.measure(iq)
        history=None
        for level in self.levels:
            now=level.score(tensors,v,fields)
            if history is not None:
                upto=history.shape[1]
                now[:,:upto]=np.minimum(history,now[:,:upto])
            require(np.isfinite(now).all(),'Unusable membership margins')
            history=now
            yield now

    def verify_one(self,iq,tensors,v):
        require(iq.shape==(1,2,256),'One received packet only')
        final=list(self.scores(iq,tensors,v))[-1][0,:,0]
        margin=float(final.max())
        return dict(margin=margin,accepted=margin>=0.,witness=self.names[int(final.argmax())])


class System:
    """B1 public inference API. The classifier and verifier have separate state."""
    def __init__(self,readout,verifier,classifier):
        current=classifier.registration
        require(verifier.names==current.names and verifier.ids==current.ids,'Front ends use different rosters')
        self.readout,self.verifier,self.classifier=readout,verifier,classifier

    def predict_one(self,received):
        import torch
        require(received.shape==(2,256) and received.dtype==np.float32 and np.isfinite(received).all(),
                'One aligned received WiSig packet required')
        torch.cuda.synchronize()
        t=perf_counter()
        iq=received[None]
        tensors,v,pair=self.readout(iq)
        torch.cuda.synchronize()
        a=perf_counter()
        closed=self.classifier.predict_one(*pair)
        b=perf_counter()
        gate=self.verifier.verify_one(iq,tensors,v)
        end=perf_counter()
        return dict(**gate,proposal=closed['winner'],output=closed['winner'] if gate['accepted'] else None,
                    times_ms=[1000*(a-t),1000*(b-a),1000*(end-b),1000*(end-t)])

def load_system(config,n=26):
    """Load the approved prefix only, with no access to any query file."""
    c,rt,root=runtime(config)
    check(c)
    require(n in STAGES and panel(c)==FIRST and c['detector_run']==DETECTOR
            and c['verifier']=='budget_endpoint','Wrong deployed configuration')
    parent,paths=temporal.frozen(root,c)
    origin=replay.reference_state(c,root)
    detector=root.parent/DETECTOR/'osr'
    meta=read(detector/'complete.json')
    require(meta['space']==POSITION and meta['run']==DETECTOR and meta['base']==c['block_run']
            and meta['upstream']==FIRST and meta['primary']==physical.PRIMARY,'Incorrect source model')
    api=published(rt['project'],c,'scalr_pooled_run')
    dev,rule=replay.device(c,rt,api)
    readout=Readout(api,dev,c['batch'])
    verifier=Verifier()
    active=None
    snap=temporal.Snapshot((),(),())
    classifiers=[]
    stats=[]
    for count,sid,tx,ids,y,x in support(root.parent,c):
        start=perf_counter()
        snap=snap.extend(tx,ids)
        with np.load(origin/f'support-{count-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and tuple(f['names'])==snap.names and int(f['k'])==20
                    and np.array_equal(f['ids'],ids) and np.array_equal(f['a_observed_iq'],x),
                    'Wrong R148 registration delta')
            pair=tuple({k[2:]:f[k] for k in f if k.startswith(prefix)} for prefix in ('a_','b_'))
            pair[1]['observed_iq']=pair[0]['observed_iq']
        active=api.SharedBudget.extend(active,20,tx,pair,y,ids,rule,sid)
        classifier=api.protected.ProtectedBudget.prepare(active)
        classifiers.append(classifier)
        mid=perf_counter()
        level=Level.load(paths,parent,detector,snap,sid,active.combined.support)
        verifier.append(level)
        require(active.names==snap.names and active.ids==snap.ids,'Inconsistent registrations')
        sources=[detector/f'fields-{count}.npz',parent/f'osr-{count}.npz']
        sources.extend(d/f'{s}-{count}.npz' for s in ('clock','plane','base') for d in paths)
        stats.append(dict(n=count,sid=sid,count=len(snap.ids),classifier_prepare_s=mid-start,
                     detector_prepare_s=perf_counter()-mid,detector_bytes=sum(f.stat().st_size for f in sources)))
        print('ENDPOINT_FROZEN',stats[-1],flush=True)
        if count==n:
            break
    return System(readout,verifier,classifiers[-1]),classifiers,stats


def run(path,config):
    import torch
    c,rt,root=runtime(config)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr','Unexpected worker')
    out=root/path
    out.mkdir()
    system,classifiers,rows=load_system(config)
    api=system.readout.api
    for level in system.verifier.levels:
        level.snapshot.save(out/f'osr-{len(level.snapshot.names)}.npz')
    probe=np.random.default_rng(2026123017).normal(size=(2,256)).astype('f')
    sample=system.predict_one(probe)
    require(sample['proposal'] in system.verifier.names and np.isfinite(sample['margin']),
            'Invalid standalone model')
    print('SINGLE_PACKET_READY',sample['times_ms'],flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected observed fields')
        keys,iq=f['ids'],f['iq']
        require(len(set(keys))==len(keys)==len(iq) and not set(keys)&set(system.verifier.ids),'Invalid packet set')
    tic=perf_counter()
    tensors,v,pair=system.readout(iq)
    front_s=perf_counter()-tic
    print('FRESH_FEATURES',len(keys),front_s,flush=True)
    values=[[] for _ in rows]
    predictions=[[] for _ in rows]
    reference=[[] for _ in rows]
    for j in range(0,len(keys),64):
        item=slice(j,j+64)
        a,b=(replay.take(t,item) for t in pair)
        stream=system.verifier.scores(iq[item],tuple(t[item] for t in tensors),tuple(t[item] for t in v))
        for i,(gate,model) in enumerate(zip(stream,classifiers,strict=True)):
            evidence=model.evaluate(a,b,controls=False)
            names=model.registration.names
            values[i].append(gate.max(1))
            predictions[i].append(api._decisions(evidence['rank_paired'],names)[0])
            reference[i].append(api._decisions(evidence['pooled'],names)[0])
        if not j%384:
            print('NATIVE_REPLAY',j+len(a['observed_iq']),flush=True)
    total=perf_counter()-tic
    # Benchmark the fixed head of the packet file, independent of true identity or response.
    b1=[system.predict_one(x) for x in iq[:5]]
    times=np.asarray([r['times_ms'] for r in b1])
    for i,(row,level) in enumerate(zip(rows,system.verifier.levels,strict=True)):
        n=row['n']
        state=level.snapshot
        p=np.concatenate(predictions[i])
        a=np.concatenate(reference[i])
        main=np.concatenate(values[i])
        with np.load(root.parent/DETECTOR/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(keys,f['ids']) and tuple(f['support_ids'])==state.ids
                    and tuple(f['names'])==state.names and str(f['sid'])==row['sid']
                    and tuple(f['arms'])==physical.ARMS,'Mismatched historical prediction')
            old=f['scores'][:,0]
            row.update(proposal_changes=int(np.sum(f['pred']!=p)),anchor_changes=int(np.sum(f['anchor']!=a)),
                       gate_changes=int(np.sum((main[:,0]>=0)!=(old>=0))),
                       max_margin_error=float(np.max(abs(main[:,0]-old))))
        scores=np.column_stack((main[:,0],old,main[:,1],main[:,0]))
        require(np.isfinite(scores).all(),'Incomplete predictions')
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=keys,names=state.names,arms=ARMS,pred=p,anchor=a,scores=scores,
                     support_ids=state.ids,sid=row['sid'])
        if n==26:
            row.update(B1_detector_s=float(np.median(times[:,2])/1000),B1_median_ms=np.median(times,0).tolist(),
               B1_p95_ms=np.quantile(times,.95,axis=0).tolist(),latency_count=len(b1),
               B1_proposal_changes=sum(q['proposal']!=state.names[int(k)] for q,k in zip(b1,p[:5])),
               B1_gate_changes=sum(q['accepted']!=bool(v>=0) for q,v in zip(b1,main[:5,0])),
               B1_max_margin_error=float(np.max(abs(np.array([q['margin'] for q in b1])-main[:5,0]))))
        print('PARITY',n,row['proposal_changes'],row['gate_changes'],row['max_margin_error'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(keys),
          stages=rows,upstream=FIRST,base=DETECTOR,full_s=total,frontend_s=front_s,
          ms_order=['dual_frontend','R148','OSR','total'],peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
