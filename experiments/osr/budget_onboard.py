"""Onboard R288 registration from approved K20 received packets, without historic target models.

The adapter owns classification and the RX-specific frontend. Only the OSR layers
are fitted by the verifier. No source record, future name or evaluation packet
is accepted by the enrollment path.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import require,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_service as service,budget_endpoint as native,budget_blocks as blocks
from . import budget_replay as replay,budget_temporal as timeline,budget_quotient as field
from . import budget_differential as diff,budget_shrink as risk,budget_hit as hit
from . import budget_nomination as nom,budget_episode as episode,budget_oob as oob
from . import aligned_pagr as front,joint_history_verifier as history
from .budget_risk import designate
from .budget_interface import check,POSITION,panel,published,support,TWO_DAYS,STAGES


VERSION='approved-onboard-v1'


def validate_delta(previous,names,ids,received,initial):
    names=tuple(names)
    ids=tuple(ids)
    require(len(previous.width)<len(STAGES) and len(names)+len(previous.names)==STAGES[len(previous.width)]
            and all(isinstance(v,str) and v for v in names+ids)
            and (previous.names or names==tuple(initial)),'Unexpected identities or enrollment stage')
    require(isinstance(received,np.ndarray) and received.dtype==np.float32
            and received.shape==(len(ids),2,256) and np.isfinite(received).all()
            and len(ids)==20*len(names),'K20 per transmitter, device-major, I/Q first')
    return previous.extend(names,ids)


def stack(parts):
    return tuple(np.concatenate(v) for v in zip(*parts,strict=True))


def build_closed(api,prior,k,tx,signals,y,ids,rule,sid):
    state=api.SharedBudget.extend(prior,k,tx,signals,y,ids,rule,sid)
    return state,api.protected.ProtectedBudget.prepare(state)


def half_bank(api,previous,names,signals,y,ids,rule,sid,which):
    state,held=previous
    refs,probes=designate(y,which)
    reg=tuple(replay.take(v,refs) for v in signals)
    test=tuple(replay.take(v,probes) for v in signals)
    require(not set(ids[refs])&set(ids[probes]),'Training probe in its own registration')
    if held is not None:
        test=tuple({key:np.concatenate((old[key],new[key])) for key in old}
                   for old,new in zip(held,test,strict=True))
    state,model=build_closed(api,state,10,names,reg,y[refs],ids[refs],rule,f'{sid}/fold-{which}')
    z=model.evaluate(*test,controls=False)
    return (state,test),np.stack([z['rank_paired'],z['pooled']],axis=2)


class FiveShot:
    def __init__(self,folder,b,parameters):
        self.dest=folder/f'block-{b}'
        self.dest.mkdir()
        self.index=b
        self.params=parameters
        self.builder=front.Bank()
        self.values=[]
        self.errors=[]

    def append(self,tx,ids,latest,all_data,snapshot):
        n=len(snapshot.names)
        ix=blocks.block_ids(len(tx),self.index)
        feature,fields,native=(q[ix] for q in latest)
        self.builder.register(feature,fields,list(tx),ids[ix].tolist(),space=front.INPUT,
                              params=self.params if not self.builder.names else None)
        v,e=history.measure(native)
        self.values.append(v.reshape(len(tx),5,-1))
        self.errors.append(e.reshape(len(tx),5,-1))
        self.builder.save_pair(self.dest/f'base-{n}.npz',self.dest/f'plane-{n}.npz')
        with (self.dest/f'clock-{n}.npz').open('xb') as f:
            np.savez(f,x=np.concatenate(self.values),e=np.concatenate(self.errors),
                     names=self.builder.names,ids=self.builder.ids,stages=snapshot.width,space=front.INPUT)
        # Reload an immutable prefix; appending later cannot rewrite an earlier decision state.
        bank,model=blocks.load_block(self.dest,n)
        probes=oob.block_rows(snapshot.ids,self.index)
        require(bank.names==snapshot.names and not set(np.asarray(snapshot.ids)[probes])&set(bank.ids)
                and bank.ids==tuple(np.asarray(snapshot.ids)[blocks.block_ids(n,self.index)]),
                'Unexpected block membership')
        scores=np.concatenate([blocks.score_block(bank,model,*(w[probes[j:j+64]] for w in all_data))
                               for j in range(0,len(probes),64)])
        return (bank,model),probes,scores


def collect(results,n):
    table=np.empty((20*n,n,4,2))
    keep=np.zeros((20*n,4),bool)
    for b,(_,probes,scores) in enumerate(results):
        table[probes,:,b]=scores
        keep[probes,b]=True
    require(np.array_equal(keep,np.arange(4)[None]!=(np.arange(20*n)%20//5)[:,None]),
            'Expected exactly the other three blocks')
    return table.transpose(0,2,1,3)[keep].reshape(20*n,3,n,2).transpose(0,2,1,3)


def fit_gate(snapshot,sid,folder,verifier,views,fields,grad,closed,block_results):
    n=len(snapshot.names)
    raw=collect(block_results,n)
    whole=episode.Detector.fit(snapshot.names,snapshot.ids,views,POSITION)
    whole.save(folder/f'osr-{n}.npz')
    whole=episode.Detector.load(folder/f'osr-{n}.npz',snapshot.names,snapshot.ids,views,POSITION)
    common=dict(names=snapshot.names,ids=snapshot.ids,sid=sid)
    params=field.learn(fields,raw)
    with (folder/f'fields-{n}.npz').open('xb') as f:
        np.savez(f,**common,version=field.VERSION,**{f'x{i}':v for i,v in enumerate(fields)},
                 **{f'w{i}':w for i,w in enumerate(params)})
    signature=diff.learn(fields,grad,raw)
    with (folder/f'response-{n}.npz').open('xb') as f:
        np.savez(f,**common,version=diff.VERSION,**{f'd{i}':v for i,v in enumerate(grad)},
                 **{f'w{i}':w for i,w in enumerate(signature)})
    directions=[(h,None) for h in closed]
    data=nom.cross(field.similarity(fields,fields),diff.similarity(grad,grad),
                   snapshot.ids,snapshot.ids,raw,directions,0)
    terms,hits=hit.learn(data)
    weights,stats=risk.reliability(data)
    with (folder/f'reliability-{n}.npz').open('xb') as f:
        np.savez(f,**common,version=risk.VERSION,base=terms[0],full=terms[1],weights=weights)
    snapshot.save(folder/f'snapshot-{n}.npz')
    level=native.Level(snapshot,tuple(row[0] for row in block_results),whole,fields,params)
    verifier.append(level)
    gate=service.Gate.load(verifier,folder,folder,sid)
    return gate,dict(held_correct=hits,held_count=len(data),**stats)


class Onboard:
    """Register caller-supplied approved deltas in a new directory. No query reads."""
    def configure(self,c,rt):
        require(c['verifier']=='budget_onboard' and panel(c)==TWO_DAYS,'Wrong R288 registration')
        self.dev,self.rule=replay.device(c,rt,self.api)
        self.readout=native.Readout(self.api,self.dev,c['batch'])
        self.response=diff.Reader(self.dev[0],c)

    def verification_views(self,active,received):
        return active.combined.support

    def __init__(self,config,directory):
        self.config,rt,self.root=runtime(config)
        c=self.config
        check(c)
        require(c['axis_ref']=='20261226-phase2-osr-continual-wisig-s2026092701-r47'
                and c['source_bank']=='20261029-phase3-star-representation-s2026092701-r01'
                and c['pair_seed']==2026122618,'Incompatible ground parameters')
        params=front.basis(self.root,c)
        self.initial=tuple(rt['old_classes'])
        self.api=published(rt['project'],c,'scalr_pooled_run')
        self.configure(c,rt)
        self.response.smoke()
        self.dest=Path(directory)
        self.dest.mkdir(exist_ok=False)
        self.physical=[]
        self.gradients=[]
        self.inputs=[]
        self.active=None
        self.halves=[(None,None),(None,None)]
        self.banks=[FiveShot(self.dest,b,params) for b in range(4)]
        self.osr=native.Verifier()
        self.snapshot=timeline.Snapshot((),(),())
        self.stats=[]
        print('READY_FOR_APPROVALS',params['table'].shape,params['table'].nbytes,flush=True)

    def register(self,names,record_ids,received):
        """Each device contributes its own 20 observed packets in approved order."""
        t=perf_counter()
        snap=validate_delta(self.snapshot,names,record_ids,received,self.initial)
        n=len(snap.names)
        sid=self.config['splits'][len(self.stats)]
        ids=np.asarray(record_ids)
        y=np.repeat(np.arange(len(self.snapshot.names),n),20)
        tx=list(names)
        # Match the released R148 enrollment batching exactly. The OSR readout has
        # its own C8 measurement path, applied to the identical received packets.
        pair=self.api.dual.mapped(*self.dev,received,5)
        x,_,_=self.readout(received)
        self.inputs.append(x)
        all_data=stack(self.inputs)
        self.physical.append(field.measure(received))
        self.gradients.append(self.response.read(received))
        measured=perf_counter()
        print('APPROVAL_MEASURED',n,len(ids),measured-t,flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            full=pool.submit(build_closed,self.api,self.active,20,tx,pair,y,ids,self.rule,sid)
            halves=[pool.submit(half_bank,self.api,self.halves[k],tx,pair,y,ids,self.rule,sid,k)
                    for k in range(2)]
            chunks=[pool.submit(bank.append,tx,ids,x,all_data,snap) for bank in self.banks]
            active,classifier=full.result()
            need=perf_counter()
            half_states,closed=zip(*(h.result() for h in halves),strict=True)
            results=[job.result() for job in chunks]
        require(active.names==snap.names and active.ids==snap.ids,'Upstream support mismatch')
        active.save_delta(self.dest/f'support-{n-6}.npz',*pair)
        ready=perf_counter()
        gate,stats=fit_gate(snap,sid,self.dest,self.osr,self.verification_views(active,received),
                            stack(self.physical),stack(self.gradients),closed,results)
        system=service.System(self.readout,self.response,classifier,gate)
        files=[self.dest/f'{k}-{n}.npz' for k in ('osr','fields','response','reliability','snapshot')]
        files.extend(bank.dest/f'{k}-{n}.npz' for bank in self.banks for k in ('clock','plane','base'))
        stats.update(n=n,sid=sid,count=len(snap.ids),new_count=len(ids),measure_s=measured-t,
                     upstream_wall_s=need-measured,parallel_registration_s=ready-measured,
                     final_calibration_s=perf_counter()-ready,register_wall_s=perf_counter()-t,
                     detector_bytes=sum(f.stat().st_size for f in files))
        self.active,self.snapshot,self.halves=active,snap,half_states
        self.stats.append(stats)
        write(self.dest/f'registered-{n}.json',dict(version=VERSION,**stats))
        print('ONBOARD_READY',stats,flush=True)
        return system

def load_gate(folder,rosters,sids):
    """Restore the independent verifier from its files and matched registered feature views."""
    registry=native.Verifier()
    paths=[folder/f'block-{b}' for b in range(4)]
    require(len(rosters)>0 and len(rosters)==len(sids),'Missing approved prefixes')
    for n,(names,ids,views),sid in zip(STAGES[:len(rosters)],rosters,sids,strict=True):
        snap=timeline.Snapshot.load(folder/f'snapshot-{n}.npz',names,ids)
        registry.append(native.Level.load(paths,folder,folder,snap,sid,views))
    return service.Gate.load(registry,folder,folder,sids[-1])


def load_system(config,directory,n):
    """Reconstruct the classification and gate snapshots from this registration only."""
    c,rt,_=runtime(config)
    check(c)
    require(c['verifier']=='budget_onboard' and panel(c)==TWO_DAYS and n in STAGES,'Wrong approved prefix')
    api=published(rt['project'],c,'scalr_pooled_run')
    dev,rule=replay.device(c,rt,api)
    folder=Path(directory)
    sids=c['splits'][:STAGES.index(n)+1]
    active=api.SharedBudget.load(folder,n-6,sids)
    require(active.k==20 and tuple(active.names[:6])==tuple(rt['old_classes']) and active.rule==rule,
            'Wrong registered classifier')
    classifier=api.protected.ProtectedBudget.prepare(active)
    rosters=[]
    while active is not None:
        rosters.append((active.names,active.ids,active.combined.support))
        active=active.previous
    gate=load_gate(folder,list(reversed(rosters)),sids)
    return service.System(native.Readout(api,dev,c['batch']),diff.Reader(dev[0],c),classifier,gate)


class Trial(Onboard):
    """Only this audit adapter opens the already approved roster capsule."""
    def __init__(self,config):
        c,_,root=runtime(config)
        require(c['policy_run']==service.REFERENCES[-1],'Unexpected audit reference')
        super().__init__(config,root/'registry')
        self.approvals=support(root.parent,c)
        self.cfg_path=config

    def register_next(self):
        n,sid,names,ids,y,x=next(self.approvals)
        require(sid==self.config['splits'][len(self.stats)] and
                np.array_equal(y,np.repeat(np.arange(len(self.snapshot.names),n),20)),'Wrong approved order')
        model=self.register(names,ids,x)
        if n==STAGES[-1]:
            tick=perf_counter()
            model=load_system(self.cfg_path,self.dest,n)
            require(model.gate.packed.names==self.snapshot.names and model.gate.packed.ids==self.snapshot.ids,
                    'Reload changed the registration')
            self.stats[-1]['reload_s']=perf_counter()-tick
            print('RESTORED_FOR_AUDIT',n,self.stats[-1]['reload_s'],flush=True)
        return model


def run(path,config):
    c,_,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,service.ARMS,service.PRIMARY)
        return
    require(path=='osr','Wrong live-registration path')
    service.audit(config,factory=Trial)


if __name__=='__main__':
    run(*sys.argv[1:])
