"""Evaluate each registration prefix once per packet without changing the R267 rule."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from pathlib import Path
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require,read,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import STAGES,POSITION,check,panel,published,original,FIRST
from . import budget_temporal as prev,budget_replay as replay,budget_endpoint as base
from . import budget_episode as episode,budget_quotient as physical
from . import joint_history_verifier as history

PRIMARY='shared_prefix'
ARMS=(PRIMARY,'r267_reference','without_physics','anchor_lr')


def guard_prefixes(model,x,e):
    """Each new group starts now; all earlier groups retain the lower bound."""
    states,refs,heads=model
    old=None
    for j,(n,source,center,w) in enumerate(states):
        score=((history.guard.evaluate(source,x,e)-center)@w)[:,0]
        if j:
            models,mu,sd=refs[j]
            t=sum(history.match.readout(v,x,e)[0] for v in models)/5.
            score+=history.match.evaluate(heads[j-1],(t-mu)/sd)[:,0]
        value=np.broadcast_to(score[:,None],(len(x),n)).copy()
        if old is not None:
            value[:,:old.shape[1]]=np.minimum(value[:,:old.shape[1]],old)
        yield np.tanh(.5*value)
        old=value


def block_prefixes(block,tensors,m):
    bank,additional=block
    f,h,_=tensors
    old=None
    answers=[]
    for frame,extra in zip(bank._frames(f,h,0),guard_prefixes(additional,*m),strict=True):
        _,_,claim,rescue=frame
        current=np.maximum(claim,rescue)
        if old is not None:
            current[:,:old.shape[1]]=np.minimum(current[:,:old.shape[1]],old)
        answers.append(np.stack((current,extra),axis=-1))
        old=current
    return answers


def increment(g,table,params):
    # Only full conditional logits are needed; omit unused diagnostics.
    result=[]
    for b in range(4):
        keep=np.arange(20)//5!=b
        z=physical.episode_features(g[:,:,keep],np.delete(table.sum(3),b,axis=2))
        result.append(physical.apply(z[1],params[1])-physical.apply(z[0],params[0]))
    return np.mean(result,axis=0)


@dataclass(frozen=True)
class PackedVerifier:
    names: tuple
    ids: tuple
    current: object
    rules: tuple
    executor: object=None

    @classmethod
    def prepare(cls,verifier,executor=None):
        require(len(verifier.levels)>0,'No registered state')
        live=verifier.levels[-1]
        rules=[]
        for i,row in enumerate(verifier.levels):
            snap=row.snapshot
            n=STAGES[i]
            require(snap.width==STAGES[:i+1] and snap.names==live.snapshot.names[:n] and
                    snap.ids==live.snapshot.ids[:20*n] and
                    all(np.array_equal(x,full[:20*n]) for x,full in
                        zip(row.enrollment.gallery,live.enrollment.gallery,strict=True)) and
                    all(np.array_equal(x,full[:20*n]) for x,full in zip(row.template,live.template,strict=True)),
                    'Nonidentical enrollment prefix')
            rules.append((n,row.enrollment.parameters[0],row.parameters[:2]))
        return cls(live.snapshot.names,live.snapshot.ids,live,tuple(rules),executor)

    def compute(self,iq,tensors,v):
        return self.evidence(iq,tensors,v)[0]

    def evidence(self,iq,tensors,v):
        """Return the current packet's named margins and matched block and physical terms."""
        require(iq.shape==(len(v[0]),2,256) and all(len(iq)==len(x) for x in tensors),
                'Mismatched packet views')
        signal=physical.measure(iq)
        m=history.measure(tensors[2])
        if self.executor is None:
            terms=[block_prefixes(blk,tensors,m) for blk in self.current.blocks]
        else:
            work=[self.executor.submit(block_prefixes,b,tensors,m) for b in self.current.blocks]
            terms=[job.result() for job in work]
        cross=episode.evidence(v,self.current.enrollment.gallery).reshape(len(iq),len(self.names),20,-1)
        gram=physical.similarity(signal,self.current.template).reshape(len(iq),len(self.names),20,-1)
        claims=None
        for i,(n,cal,params) in enumerate(self.rules):
            table=np.stack([block[i] for block in terms],axis=2)
            require(table.shape==(len(iq),n,4,2),'Missing enrollment group')
            rel,comp,_=episode.summaries(cross[:,:n])
            membership=episode.apply(np.column_stack((rel,comp)),cal)
            gain=increment(gram[:,:n],table,params)
            raw=prev.lower(table.sum(3))+np.tanh(.5*membership[:,None])
            now=np.stack((raw+np.tanh(.5*gain[:,None]),raw),axis=-1)
            if claims is not None:
                now[:,:claims.shape[1]]=np.minimum(now[:,:claims.shape[1]],claims)
            claims=now
        require(np.isfinite(claims).all(),'Nonfinite registration evidence')
        return claims,table,signal,gram

    def verify_one(self,iq,tensors,v):
        require(len(iq)==1,'One packet only')
        row=self.compute(iq,tensors,v)[0,:,0]
        return dict(margin=float(row.max()),witness=self.names[int(row.argmax())],accepted=bool(row.max()>=0.))


def attach(system,executor=None):
    """Retain the original classifier object. An executor, if supplied, belongs to the caller."""
    return base.System(system.readout,PackedVerifier.prepare(system.verifier,executor),system.classifier)


def registered(states,parent,paths,originals,model_dir,views):
    # Current roster is the outer loop. No earlier audit reads any later identity.
    verifier=base.Verifier()
    raw=None
    for state,row in states:
        n=row['n']
        start=len(verifier.ids)
        with np.load(originals/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==row['sid'] and tuple(f['names'])==state.names and
                    tuple(f['ids'])==state.ids[start:],'Wrong upstream delta')
            a,b=({k[2:]:f[k] for k in f if k.startswith(pre)} for pre in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
            delta=views(a,b)
        raw=delta if raw is None else tuple(np.concatenate(p) for p in zip(raw,delta,strict=True))
        level=base.Level.load(paths,parent,model_dir,state,row['sid'],raw)
        verifier.append(level)
        t=perf_counter()
        compact=PackedVerifier.prepare(verifier)
        row.update(pack_s=perf_counter()-t,
             retained_prefixes=len(compact.rules),active_block_states=len(compact.current.blocks))
        print('PACKED',n,row['pack_s'],flush=True)
    return verifier
def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_fast' and panel(c)==FIRST and
            c['detector_run']==base.DETECTOR,'Expected single-day R267')
    parent,paths=prev.frozen(root,c)
    origin=replay.reference_state(c,root)
    model_dir=root.parent/c['detector_run']/'osr'
    meta=read(model_dir/'complete.json')
    require(meta['base']==c['block_run'] and meta['upstream']==FIRST and meta['space']==POSITION
            and meta['primary']==physical.PRIMARY,'Incorrect reference')
    api=published(rt['project'],c,'scalr_pooled_run')
    replay.device(c,rt,api)
    out=root/path
    out.mkdir()
    states=prev.enroll(root,c,out,paths)
    verifier=registered(states,parent,paths,origin,model_dir,api.protected.views)
    print('ALL_PREFIXES_FROZEN',flush=True)
    ids,features=replay.observations(root,origin,verifier.ids)
    v=api.protected.views(*features)
    iq=features[0]['observed_iq']
    with np.load(parent/'blind_observations.npz',allow_pickle=False) as f:
        require(np.array_equal(ids,f['ids']) and np.array_equal(f['x'][:,-512:],iq.reshape(len(iq),-1)),
                'Unmatched measured descriptors')
        tensors=tuple(f[k] for k in ('f','h','x'))
    active=base.Verifier()
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i,(state,row) in enumerate(states):
            active.append(verifier.levels[i])
            n=row['n']
            serial=PackedVerifier.prepare(active)
            parallel=PackedVerifier.prepare(active,executor)
            def subset(part):
                return iq[part],tuple(t[part] for t in tensors),tuple(x[part] for x in v)
            latency=[]
            sample=[]
            for j in range(-1,5 if n==26 else 1):
                index=max(0,j)
                packet=subset(slice(index,index+1))
                controls=[active,serial,parallel]
                signals=[]
                timing=[]
                order=np.roll(np.arange(3),j)
                ans={}
                for k in order:
                    t=perf_counter()
                    ans[k]=controls[k].verify_one(*packet),1000.*(perf_counter()-t)
                for k in range(3):
                    signals.append(ans[k][0])
                    timing.append(ans[k][1])
                if j>=0:
                    latency.append(timing)
                    sample.append([r['margin'] for r in signals])
            tic=perf_counter()
            s=np.concatenate([serial.compute(*subset(slice(j,j+64))).max(1)
                              for j in range(0,len(ids),64)])
            row['detector_s']=perf_counter()-tic
            times=np.asarray(latency)
            med=np.median(times,axis=0)
            row.update(B1_detector_s=float(med[1]/1000.),B1_median_ms=med.tolist(),
                       B1_p95_ms=np.quantile(times,.95,axis=0).tolist(),B1_count=len(times),
                       B1_max_error=float(abs(np.array(sample)-s[:len(sample),:1]).max()))
            with np.load(model_dir/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(f['ids'],ids) and tuple(f['support_ids'])==state.ids and
                        tuple(f['names'])==state.names and str(f['sid'])==row['sid'] and
                        tuple(f['arms'])==physical.ARMS,'Wrong reference')
                old,p,a=f['scores'][:,0],f['pred'],f['anchor']
            scores=np.column_stack((s[:,0],old,s[:,1],s[:,0]))
            row.update(gate_changes=int(((s[:,0]>=0)!=(old>=0)).sum()),
                       max_margin_error=float(abs(s[:,0]-old).max()))
            with (out/f'pred-{n}.npz').open('xb') as file:
                np.savez(file,names=state.names,ids=ids,sid=row['sid'],support_ids=state.ids,
                         arms=ARMS,pred=p,anchor=a,scores=scores)
            print('PREFIX_SCORED',n,row,flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=[r for _,r in states],upstream=FIRST,base=c['detector_run'],
          ms_order=['independent_prefixes','packed','threaded']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
