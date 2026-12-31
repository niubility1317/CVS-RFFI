"""Native R288 incremental verification. No evaluation-time files are needed by load_system.

Only the audit function below reads the independent evaluation capsule and the prior predictions.
The operational gate takes the external nomination as supplied, without re-ranking identities.
"""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np

from experiments.pamf_phase2_practical.io import require,read,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_endpoint as single,budget_fast as fast,budget_temporal as timeline
from . import budget_replay as replay,budget_quotient as field,budget_nomination as nom
from . import budget_differential as diff,budget_shrink as risk
from .budget_interface import STAGES,POSITION,TWO_DAYS,check,panel,original,published,support

PRIMARY='native_utility'
ARMS=(PRIMARY,'held_replay','direct_hit','signature','field','anchor_lr')
PREFIX='20261230-phase2-osr-budget-wisig-s2026092701-r'
REFERENCES=(PREFIX+'268',PREFIX+'282',PREFIX+'288')


def resolve(c,runs):
    check(c)
    expected=(c['detector_run'],c['signature_run'],c['policy_run'])
    require(c['verifier']=='budget_service' and panel(c)==TWO_DAYS and expected==REFERENCES,
            'Wrong service snapshots')
    dirs=[runs/name/'osr' for name in expected]
    for root,primary,parent in zip(dirs,(field.PRIMARY,diff.PRIMARY,risk.PRIMARY),
                                   (c['block_run'],expected[0],expected[0]),strict=True):
        meta=read(root/'complete.json')
        require(meta['run']==root.parent.name and meta['upstream']==TWO_DAYS
                and meta['base']==parent and meta['primary']==primary and meta['space']==POSITION,
                'Wrong frozen model')
    require(meta['signature']==expected[1],'Incompatible nomination reliability')
    return tuple(dirs)


@dataclass(frozen=True)
class Gate:
    """The registered OSR state. The caller owns the frozen classifier and signal encoder."""
    packed: object
    sensitivity: object
    parameters: tuple

    @classmethod
    def load(cls,verifier,sig,policy,sid):
        packed=fast.PackedVerifier.prepare(verifier)
        n=len(packed.names)
        state=packed.current.snapshot
        sensor=diff.Detector.load(sig/f'response-{n}.npz',state,sid,packed.current.template)
        with np.load(policy/f'reliability-{n}.npz',allow_pickle=False) as f:
            require(str(f['version'])==risk.VERSION and str(f['sid'])==sid and tuple(f['ids'])==packed.ids
                    and tuple(f['names'])==packed.names,'Incompatible enrollment snapshot')
            return cls(packed,sensor,(f['base'],f['full'],f['weights']))

    def scores(self,iq,tensors,v,signatures,closed,p,a):
        n=len(self.packed.names)
        require(closed.shape==(len(iq),n,2) and p.shape==a.shape==(len(iq),)
                and all(len(z)==len(iq) for z in signatures)
                and np.all((p>=0)&(p<n)&(a>=0)&(a<n)),'Wrong closed candidates or number of packets')
        claims,table,phys,gram=self.packed.evidence(iq,tensors,v)
        old=claims[:,:,0].max(1)
        signal=self.sensitivity.logits(phys,signatures,table)
        extra=diff.decisions(signal,old)[:,0]
        h=diff.similarity(signatures,self.sensitivity.signature).reshape(len(iq),n,20,-1)
        observation=nom.observed(closed,table,gram,h)
        score,conditional=risk.policy(self.parameters,observation,p,a,old,extra)
        main=score[:,0]
        direct=score[:,risk.ARMS.index('direct_hit')]
        return np.column_stack((main,direct,extra,old,score[:,-1])),conditional

    def verify_one(self,iq,tensors,v,signature,closed,proposed,anchor):
        """Verify one nomination. Acceptance controls disclosure of the proposed name only."""
        require(iq.shape==(1,2,256) and proposed in self.packed.names and anchor in self.packed.names,
                'A single packet and a currently enrolled nomination are required')
        p=np.array([self.packed.names.index(proposed)])
        a=np.array([self.packed.names.index(anchor)])
        result,conditional=self.scores(iq,tensors,v,signature,closed,p,a)
        margin=float(result[0,0])
        return dict(proposal=proposed,accepted=margin>=0.,output=proposed if margin>=0. else None,
                    margin=margin,member_evidence=float(result[0,2]),
                    hit_before=float(conditional[0,0]),hit_after=float(conditional[0,-1]))


@dataclass(frozen=True)
class System:
    readout: object
    response: object
    classifier: object
    gate: Gate

    def __post_init__(self):
        reg=self.classifier.registration
        require(reg.names==self.gate.packed.names and reg.ids==self.gate.packed.ids,'Different rosters')

    def predict_one(self,received):
        import torch
        require(received.shape==(2,256) and received.dtype==np.float32 and np.isfinite(received).all(),
                'One finite float32 [2,256] delay-corrected packet required')
        torch.cuda.synchronize()
        t=perf_counter()
        iq=received[None]
        tensors,v,pair=self.readout(iq)
        torch.cuda.synchronize()
        u=perf_counter()
        row=self.classifier.predict_one(*pair)
        names=self.gate.packed.names
        anchor=self.readout.api._decisions(row['anchor_scores'][None],names)[0][0]
        z=np.stack((row['scores'],row['anchor_scores']),axis=1)[None]
        w=perf_counter()
        features=self.response.read(iq)
        mid=perf_counter()
        answer=self.gate.verify_one(iq,tensors,v,features,z,row['winner'],names[int(anchor)])
        end=perf_counter()
        return dict(**answer,times_ms=[1000*(u-t),1000*(w-u),1000*(mid-w),1000*(end-mid),
                                      1000*(end-w),1000*(end-t)])


class Enrollment:
    """Advance one approved support delta at a time. Previous Systems are immutable snapshots."""
    def __init__(self,config):
        c,rt,self.root=runtime(config)
        self.config=c
        self.refs=resolve(c,self.root.parent)
        self.parent,self.paths=timeline.frozen(self.root,c)
        self.origin=replay.reference_state(c,self.root)
        self.api=published(rt['project'],c,'scalr_pooled_run')
        dev,self.rule=replay.device(c,rt,self.api)
        self.readout=single.Readout(self.api,dev,c['batch'])
        self.response=diff.Reader(dev[0],c)
        self.response.smoke()
        self.iterator=support(self.root.parent,c)
        self.active=None
        self.verifier=single.Verifier()
        self.snapshot=timeline.Snapshot((),(),())
        self.stats=[]

    def register_next(self):
        require(len(self.stats)<len(STAGES),'No further approved enrollment')
        n,sid,tx,ids,y,x=next(self.iterator)
        start=perf_counter()
        snap=self.snapshot.extend(tx,ids)
        with np.load(self.origin/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and tuple(f['names'])==snap.names and int(f['k'])==20
                    and np.array_equal(f['ids'],ids) and np.array_equal(f['a_observed_iq'],x),
                    'Changed R148 support')
            pair=tuple({k[2:]:f[k] for k in f if k.startswith(prefix)} for prefix in ('a_','b_'))
            pair[1]['observed_iq']=pair[0]['observed_iq']
        active=self.api.SharedBudget.extend(self.active,20,tx,pair,y,ids,self.rule,sid)
        classifier=self.api.protected.ProtectedBudget.prepare(active)
        mid=perf_counter()
        model,sig,policy=self.refs
        level=single.Level.load(self.paths,self.parent,model,snap,sid,active.combined.support)
        self.verifier.append(level)
        gate=Gate.load(self.verifier,sig,policy,sid)
        result=System(self.readout,self.response,classifier,gate)
        files=[model/f'fields-{n}.npz',self.parent/f'osr-{n}.npz',
               sig/f'response-{n}.npz',policy/f'reliability-{n}.npz']
        files.extend(folder/f'{k}-{n}.npz' for k in ('clock','plane','base') for folder in self.paths)
        stats=dict(n=n,sid=sid,count=len(snap.ids),classifier_prepare_s=mid-start,
                   detector_prepare_s=perf_counter()-mid,detector_bytes=sum(v.stat().st_size for v in files))
        self.snapshot,self.active=snap,active
        self.stats.append(stats)
        print('APPROVED_STATE',stats,flush=True)
        return result


def load_system(config,n=26):
    require(n in STAGES,'Invalid approved prefix')
    state=Enrollment(config)
    for _ in range(STAGES.index(n)+1):
        system=state.register_next()
    return system

def predict_frozen(sequence):
    """Complete every prefix using only approved registrations and unlabeled packets."""
    out=sequence.root/'osr'
    out.mkdir()
    systems=[]
    for n in STAGES:
        system=sequence.register_next()
        systems.append(system)
        sequence.snapshot.save(out/f'osr-{n}.npz')
        sample=system.predict_one(np.random.default_rng(1).normal(size=(2,256)).astype('f'))
        require(np.isfinite(sample['margin']) and sample['proposal'] in sequence.snapshot.names,
                'Invalid service smoke')
        print('VERIFIER_READY',n,sample['times_ms'],flush=True)
    cap,_=original(sequence.root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet information')
        keys,iq=f['ids'],f['iq']
    require(len(iq)==len(keys)==len(set(keys)) and not set(keys)&set(sequence.snapshot.ids),
            'Invalid packet set')
    t=perf_counter()
    tensors,v,pair=sequence.readout(iq)
    mid=perf_counter()
    signatures=sequence.response.read(iq)
    signature_s=perf_counter()-mid
    print('FRESH_PACKET_FEATURES',len(keys),mid-t,signature_s,flush=True)
    predictions=[]
    for system,row in zip(systems,sequence.stats,strict=True):
        tick=perf_counter()
        names=system.gate.packed.names
        values=[]
        for start in range(0,len(iq),64):
            ix=slice(start,start+64)
            data=tuple(replay.take(w,ix) for w in pair)
            pred=system.classifier.evaluate(*data,controls=False)
            p=sequence.api._decisions(pred['rank_paired'],names)[0]
            a=sequence.api._decisions(pred['pooled'],names)[0]
            closed=np.stack((pred['rank_paired'],pred['pooled']),axis=2)
            scores,_=system.gate.scores(iq[ix],tuple(d[ix] for d in tensors),tuple(z[ix] for z in v),
                          tuple(w[ix] for w in signatures),closed,p,a)
            values.append((p,a,scores))
        p,a,scores=[np.concatenate(z) for z in zip(*values,strict=True)]
        row['classifier_and_gate_s']=perf_counter()-tick
        b1=[system.predict_one(x) for x in iq[:12 if row['n']==26 else 2]]
        times=np.asarray([q['times_ms'] for q in b1])
        k=len(b1)
        row.update(B1_detector_s=float(np.median(times[:,4])/1000),B1_median_ms=np.median(times,0).tolist(),
                   B1_p95_ms=np.quantile(times,.95,axis=0).tolist(),latency_count=k,
                   B1_proposal_changes=sum(q['proposal']!=names[int(u)] for q,u in zip(b1,p[:k],strict=True)),
                   B1_gate_changes=sum(q['accepted']!=bool(u>=0.) for q,u in zip(b1,scores[:k,0],strict=True)),
                   B1_max_margin_error=float(abs(np.array([q['margin'] for q in b1])-scores[:k,0]).max()))
        predictions.append((p,a,scores))
        print('NATIVE_SCORES',row['n'],row['classifier_and_gate_s'],row['B1_median_ms'],flush=True)
    elapsed=perf_counter()-t
    print('ALL_NATIVE_PREDICTIONS_FIXED',elapsed,flush=True)
    return out,systems,keys,predictions,mid-t,signature_s,elapsed


def audit(config,factory=Enrollment):
    import torch
    sequence=factory(config)
    c=sequence.config
    out,systems,keys,predictions,frontend_s,signature_s,elapsed=predict_frozen(sequence)
    # Only after the entire native run, align with previous predictions. No query label is read.
    for system,row,(p,a,fresh) in zip(systems,sequence.stats,predictions,strict=True):
        n=row['n']
        state=system.gate.packed
        with np.load(sequence.root.parent/c['policy_run']/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(keys,f['ids']) and tuple(f['support_ids'])==state.ids
                    and tuple(f['names'])==state.names and str(f['sid'])==row['sid']
                    and tuple(f['arms'])==risk.ARMS,'Wrong reference record')
            ref=f['scores'][:,[risk.ARMS.index(k) for k in (risk.PRIMARY,'direct_hit','signature','field','anchor_lr')]]
            changes=((fresh>=0)!=(ref>=0)).sum(0)
            row.update(proposal_changes=int(np.sum(f['pred']!=p)),anchor_changes=int(np.sum(f['anchor']!=a)),
                       gate_changes=int(changes[0]),changes_by_path=changes.tolist(),
                       max_margin_error=float(np.max(abs(fresh[:,0]-ref[:,0]))))
        scores=np.column_stack((fresh[:,0],ref[:,0],fresh[:,1:]))
        require(np.isfinite(scores).all() and scores.shape==(len(keys),len(ARMS)),'Incomplete prediction')
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=keys,arms=ARMS,names=state.names,sid=row['sid'],pred=p,anchor=a,
                     support_ids=state.ids,scores=scores)
        print('MATCHED',row,flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(keys),stages=sequence.stats,upstream=TWO_DAYS,base=c['policy_run'],frontend_s=frontend_s,
          signature_s=signature_s,full_s=elapsed,peak_mib=torch.cuda.max_memory_reserved()/2**20,
          ms_order=['dual_frontend','R148','input_response','verification','all_osr','end_to_end']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


def run(path,config):
    c,_,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr','Wrong native entry')
    audit(config)


if __name__=='__main__':
    run(*sys.argv[1:])
