"""Run the published SCALR R88 main readout on an independent OSR episode."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def predict(view, config):
    # Load the immutable SCALR package first in a separate interpreter. No OSR scores enter it.
    import experiments
    cfg = json.loads(Path(config).read_text(encoding='utf8'))
    release = Path.cwd().parents[1]/'releases'/(cfg['r88_run']+'-release')
    if (view not in ('practical','clean') or cfg['r88_commit']!='7b9fa1594d96b9d6394f2f081669e4c3a7d52959'
            or cfg['r88_run']!='20261227-phase2-scalr-neighbor-mix03-s2026092701-r88'):
        raise ValueError('Unexpected R88 source or observation')
    experiments.__path__ = [str(release/'experiments'),*experiments.__path__]
    from experiments.pamf_phase2_practical import scalr_confirm as r88
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from experiments.pamf_phase2_practical.io import read, require, write
    from .predict import check, take
    require(Path(r88.__file__).resolve().is_relative_to(release.resolve()),'R88 release unavailable')
    cfg,rt,root = runtime(config)
    clean = view=='clean'
    if cfg.get('verifier')=='aligned_fields':
        require(not clean,'Only the compensated practical panel is eligible')
        cap = root.parent/cfg['aligned_run']/'open_capsule'
        spec = cfg
    else:
        cap = (root if clean else root.parent/cfg['practical_run'])/'capsule'
        spec = cfg if clean else dict(cfg,paired_clean=False,capsule=cfg['practical_capsule'],
                                      splits=cfg['practical_splits'])
    check(read(cap/'manifest.json'),spec)
    out = root/view
    out.mkdir()
    reader,bridge,fixed = r88._freeze(cfg,rt)
    columns = r88.head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def mapped(x, batch):
        return r88.mapping(reader,bridge,None,columns,x,batch,include_wave=True)

    states,ids,names,rows = [],[],[],[]
    for n,sid in zip(cfg['stages'],spec['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as d:
            added,tx,iq = take(d,spec,sid,len(names),n,ids)
            y = d['y']
        names.extend(tx)
        ids.extend(added)
        require(names[:6]==rt['old_classes'] and len(set(names))==n,'Wrong support prefix')
        version = cfg['run_id']+'/S0Q0/'+sid
        tic = perf_counter()
        f = mapped(iq,5)
        if not states:
            state = r88.Registration.start(names,f,y,added,path='S0Q0',version=version,
                                            fixed=fixed,readout='neighbor')
        else:
            state = states[-1].append(tx,f,y,added,version=version)
        states.append(state)
        duration = perf_counter()-tic
        # Same serialized support components as the official R88 loader.
        for kind,bank in [('local',state.methods),('wave',state.waves),('neighbor',state.frontiers),
                          ('resample',state.policies),('pressure',state.corrections)]:
            if bank[-1] is not None:
                bank[-1].save(out/f'{kind}-{n-6}.npz')
        rows.append(dict(classes=n,split=sid,added=len(added),registration_s=duration))
        print('R88_FROZEN',view,n,len(ids),round(duration,3),flush=True)

    with np.load(cap/'query.npz',allow_pickle=False) as data:
        require(set(data)=={'ids','iq'},'Unexpected R88 query fields')
        qids = data['ids']
        require(len(set(qids))==len(qids)==len(data['iq'])==1728 and not set(qids)&set(ids),
                'Invalid or overlapping R88 queries')
        q = mapped(data['iq'],rt['batch_size'])
    for state,row in zip(states,rows,strict=True):
        n = row['classes']
        tic = perf_counter()
        winners = []
        for i in range(0,len(qids),rt['decision_batch']):
            batch = r88.subset(q,slice(i,i+rt['decision_batch']))
            logits = r88.band_scores(state,batch)['neighbor']
            if not i:
                single = state.predict_one(r88.subset(batch,np.array([0])))
                require(np.allclose(single['scores'],logits[0],rtol=0,atol=1e-8),'R88 batch drift')
            winners.append(r88._decisions(logits,names[:n])[0])
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=qids,names=names[:n],split=row['split'],y=np.concatenate(winners),arm='neighbor')
        row.update(query_count=len(qids),decision_s=perf_counter()-tic)
        print('R88_PREDICTED',view,n,len(qids),round(row['decision_s'],3),flush=True)
    write(out/'complete.json',dict(path=view,module='R88/neighbor',input_path='S0Q0',
          release=str(release),records=rows,truth_read=False,query_fit=False,model_seed=cfg['seed'],
          parent=cfg['parent'],gpu=os.environ['CUDA_VISIBLE_DEVICES']))


if __name__=='__main__':
    predict(*sys.argv[1:])
