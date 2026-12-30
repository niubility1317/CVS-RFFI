"""PAGR-only B1 execution of the R122 and strict policies on R220 / R243."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import scalr_dual as dual, scalr_live_run as live, scalr_handoff_panel as offline
from .io import read, write, require
from .scalr_delayed_handoff import DelayedSnapshot, RUN
from .scalr_packed_pair import PhaseFrontend
from .scalr_shared_run import context
from .scalr_single_packet import POLICIES


MODULE='experiments.pamf_phase2_practical.scalr_delayed_run'


def check(cfg):
    folder=Path(__file__).parents[2]/'configs'
    phase=read(folder/'pamf_phase2_scalr_phase_batch_20261230.json')
    prior=read(folder/'pamf_phase2_scalr_robust_handoff_20261230.json')
    live.check(phase)
    offline.check(prior)
    verifiers={k:prior['verifiers'][k] for k in ('R220','R243')}
    require(cfg==dict(phase,run_id=cfg['run_id'],solver='delayed_handoff',
                      backcheck=prior['run_id'],verifiers=verifiers) and
            cfg['run_id'] not in (phase['run_id'],prior['run_id']) and verifiers['R243']['run_id']==RUN,
            'Wrong R243 live roster or score reference')


def quantiles(seconds):
    v=np.asarray(seconds)
    require(v.shape==(1728,) and np.isfinite(v).all() and (v>=0).all(),'Incomplete latency')
    return dict(zip(('p50_ms','p95_ms','mean_ms'),
                    [float(x)*1000 for x in (*np.percentile(v,[50,95]),v.mean())],strict=True))


def predict(cfg,rt,root):
    import torch
    from experiments.osr import delayed_group_verifier as core
    from experiments.osr.shared_readout_verifier import RULES
    home=root.parent
    u=cfg['units'][0]
    cap=dual.inputs(cfg,rt,home/cfg['reference'],u)
    plan=read(home.parent/'releases'/(RUN+'-release')/'configs/osr_aligned_243.json')
    require(plan['recovery_run']==cfg['aligned'] and plan['aligned_run']==cfg['reference']
            and plan['seed']==cfg['seed'] and plan['capsule']==u['capsule_id']
            and plan['recipe']==cfg['recipe'],'Mismatch with R243 PAGR registration')
    front=PhaseFrontend.load(cfg,rt)
    probe=np.random.default_rng(139).normal(size=(2,256)).astype('f')
    payload,profile=front.timed(probe,reference=True)
    require(max(profile['mapped'],profile['verifier'])<.001,'Incorrect front-end projection')
    states={}
    timings={}
    diagnostics=[]
    history=None
    for n in cfg['sessions']:
        size=n+6
        start=perf_counter()
        current=DelayedSnapshot.load(front,cfg,home,n)
        elapsed=perf_counter()-start
        result,item,columns,t,prefixes=current.evaluate(payload)
        snap=current.common
        raw=snap.classifier.registration.previous.pair.raw.predict_one(payload[0][0])
        # Full independent public six-channel observation, used only on the no-query probe.
        measurement=np.column_stack((raw['raw_scores'],-raw['local_distances'],
                   -raw['native_distances'],-raw['prototype_distances'],
                   -raw['neighbor_distances'],-raw['simplex_distances']))
        diagnostics.append(measurement[:,0])
        require(len(diagnostics)==len(prefixes) and all(np.allclose(a,b[0],rtol=1.e-7,atol=1.e-7)
                for a,b in zip(diagnostics,prefixes,strict=True)),'Changed pre-merge prefix scores')
        history,now=core.step(measurement[None],current.bias,history)
        original=core.fuse(columns['R220'][None],history,now)[0,:,0]
        error=float(np.max(abs(original-columns['R243'])))
        require(error<1.e-7,'Delayed score differs from full six-channel verification')
        gate=snap.verifier.block(*payload[1],space=snap.verifier.space)
        require(np.allclose(gate[0,:,RULES.index('locked_history_paired')],columns['R220']),
                'Baseline changed')
        public=current.predict_one(probe)
        who,margin=result['R243']['hold_consensus']
        require(public['candidate']==snap.verifier.names[who] and
                abs(public['membership_score']-margin)<1.e-6 and public['accepted']==(margin>=0),
                'Single packet does not reproduce the chosen name')
        states[n]=current
        timings[n]=dict(load_s=elapsed,probe_error=error,bias_bytes=current.bias.nbytes,
                        cache_bytes=snap.classifier.projections.nbytes)
        print('REAL_STATE_PASS',size,error,len(prefixes),flush=True)
    before=[[v.clone() for v in m.state_dict().values()] for m in (front.reader,front.net)]
    with np.load(cap/'query.npz',allow_pickle=False) as z:
        require(set(z)=={'ids','iq'},'Unexpected query fields')
        ids,records=z['ids'],z['iq']
    require(len(set(ids))==len(ids)==1728 and records.shape==(len(ids),2,256)
            and not set(ids).intersection(states[20].common.verifier.ids),'Invalid query set')
    out=root/'replay'
    out.mkdir()
    rows={(tag,n):[] for n in states for tag in cfg['verifiers']}
    costs={n:[] for n in states}
    for i,iq in enumerate(records):
        tick=perf_counter()
        payload=front.extract(iq)
        extraction=perf_counter()-tick
        for n,state in states.items():
            results,item,columns,cost,_=state.evaluate(payload)
            base=extraction+cost['classify']+cost['verify']
            costs[n].append(dict(frontend=extraction,**cost,base=base,total=base+cost['adjust']+cost['nominate']))
            for tag,decisions in results.items():
                rows[tag,n].append([decisions[key] for key in POLICIES])
        if (i+1)%32==0:
            print('LIVE_PACKETS',i+1,'of',len(ids),flush=True)
    for m,previous in zip((front.reader,front.net),before,strict=True):
        require(all(torch.equal(x,y) for x,y in zip(m.state_dict().values(),previous,strict=True)),
                'Frozen frontend changed')
    for (tag,n),trace in rows.items():
        z=np.asarray(trace)
        snap=states[n].common
        with (out/f'{tag}-{n+6}.npz').open('xb') as f:
            np.savez_compressed(f,names=snap.verifier.names,ids=ids,sid=snap.sid,policies=POLICIES,
                                winners=z[:,:,0].T.astype(np.int64),scores=z[:,:,1].T)
    for n,samples in costs.items():
        timings[n].update({k:quantiles([r[k] for r in samples]) for k in samples[0]})
    write(out/'timing.json',{str(n+6):t for n,t in timings.items()})
    write(out/'complete.json',dict(status='BLIND',truth_read=False,query_fit=False,capsule_id=u['capsule_id'],
          packets=len(ids),b1=True,model=cfg['aligned'],peak_mib=torch.cuda.max_memory_reserved()/2**20))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args=p.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=live.verify,native_queue=True)
    elif args.op=='predict':
        require(args.index==0 and args.path=='LIVE','Wrong delayed single-packet row')
        predict(cfg,rt,root)
    else:
        from .scalr_handoff_score import score,compare_offline
        score(cfg,root)
        compare_offline(cfg,root)


if __name__=='__main__':
    main()
