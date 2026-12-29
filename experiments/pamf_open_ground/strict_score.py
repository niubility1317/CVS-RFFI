"""Truth-side V scoring after seven sets of fixed source predictions."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from .metrics import evaluate
from .source import ground_context, source_rows, read, require, write


def run(row, comparison=None):
    start = perf_counter()
    root = Path.cwd()
    out = root.parents[1]/'runs'/root.name.removesuffix('-release')/row
    dest=out/'complete.json'
    if comparison:
        allowed={'20261229-phase1-pamf-scratch-wisig-m6-r04':('ce','pair'),
                 '20261229-phase1-pamf-kin-wisig-m9-r12':('kinrand',)}
        require(row.split('_')[0] in allowed.get(comparison,()),'Wrong matched comparison')
        dest=out.parent/('matched_'+row+'.json')
        out=out.parent.parent/comparison/row
        require(read(out.parent/'status.json')['complete'],'Missing original predictions')
    done, model = read(out/'predicted.json'),read(out/'freeze.json')
    continued=model.get('init')=='same_run_e10'
    if continued:
        from . import prefix
        require(row.split('_')[0] in prefix.MODES and row!=prefix.parent(row) and model['prefix_row']==prefix.parent(row)
                and model['prior_checkpoint_reads']==1 and model['updates']==720 and
                model['own_updates']==360,'Incorrect R21 fold')
    replay=model.get('init')=='calibration_only'
    if replay:
        from .calibration import PARENTS
        src=PARENTS[row.split('_')[0]]
        require(model['source_run']==done['source_run']==src and model['prior_checkpoint_reads']==1 and
                model['updates']==0 and 'three' in model['thresholds'],'Wrong calibration source')
        out=out.parent.parent/src/row
    pairedphase = model.get('init')=='pairedphase'
    if pairedphase:
        from .pairedphase import PARENTS as SOURCES, FIELDS as COLUMNS, transitions
        require(model['parents']==SOURCES and model['prior_checkpoint_reads']==2,'Wrong paired inputs')
    subspaces = model.get('init')=='strict_subspaces'
    if subspaces:
        from .subspaces import PARENTS, FIELDS
        require(model['source_run']==PARENTS[row.split('_')[0]] and model['prior_checkpoint_reads']==1,
                'Wrong strict subspace model')
    centered = model.get('init')=='exact_r04'
    if centered:
        require(model['source_run']=='20261229-phase1-pamf-scratch-wisig-m6-r04' and model['prior_checkpoint_reads']==1,
                'Missing paired source')
    require(done['row']==model['row']==row and len(done['views'])==7 and (continued or replay or pairedphase or subspaces or centered or (model['init']=='scratch'
            and model['prior_checkpoint_reads']==0)) and model['rx_held']==8,'Incomplete scratch predictions')
    _,c,files = ground_context(root.parents[1])
    _,order,_,_ = source_rows(files,c,'V')
    result = {}
    head_results = {}
    for scene,size in done['views']:
        n = size//90
        expected = order[:,:,:n].ravel()
        with np.load(out/(scene+'.npz'),allow_pickle=False) as f:
            require(size==len(expected) and np.array_equal(f['ids'],np.asarray(c['role_ids']['V'])[expected]),
                    'Wrong source validation IDs')
            ok = (f['pred'].reshape(5,3,6,n)==np.arange(6)[None,None,:,None])[:,:,model['trained']]
            result[scene] = dict(closed_seen=float(ok[:4].mean()),closed_rx8=float(ok[4].mean()))
            if model.get('head_state') is not None:
                from . import head
                logits=f['head_logits'].reshape(15,6,n,4)
                require(np.array_equal(np.asarray(model['trained'])[logits.argmax(-1)].ravel(),f['pred']),
                        'Default classifier predictions differ from saved logits')
                head_results[scene]=head.evaluate(logits,model['trained'],model['held'],model['head_state'])
            keys = ('native','center','rx','center_rx','learned','learnedv') if centered else ('native','contract','contractv')
            if subspaces:
                keys = FIELDS
            if pairedphase:
                keys=COLUMNS
            if model.get('relation_state') is not None:
                from .relations import FIELDS as side_fields
                keys=keys+side_fields
                if 'variance' in model['relation_state']:
                    from .relations import WEIGHTED
                    keys+=WEIGHTED
                if 'gains' in model['relation_state']:
                    from .directions import FIELDS as directional_fields
                    keys+=directional_fields
            for key in keys:
                grid = f[key].reshape(15,6,n,-1)
                measured = evaluate(grid,model['thresholds'][key],model['held'],held_rx=True)
                seen = evaluate(grid[:12],model['thresholds'][key],model['held'])
                measured.update({'seen_'+k:v for k,v in seen.items() if isinstance(v,(float,int))})
                if pairedphase:
                    if key=='native':
                        base,first_tau = grid,model['thresholds'][key]
                    else:
                        measured.update(transitions(base,first_tau,grid,model['thresholds'][key],model['held']))
                result[scene][key] = measured
                if key=='native' and 'three' in model['thresholds']:
                    # Same frozen vectors. Keep support allocation separate from calibration.
                    for k,layout,tau in (('three_old',3,'native'),('three',3,'three'),
                                         ('mixed',4,'native'),('mixed_cal',4,'three')):
                        result[scene][k]=evaluate(grid,model['thresholds'][tau],model['held'],
                                                  held_rx=True,mixed=layout)
                    if 'guarded' in model['thresholds']:
                        for k,layout in (('three_guard',3),('mixed_guard',4)):
                            result[scene][k]=evaluate(grid,model['thresholds']['guarded'],model['held'],
                                                      held_rx=True,mixed=layout)
                elif key=='native' and (comparison=='20261229-phase1-pamf-kin-wisig-m9-r12' or
                                      row.split('_')[0] in ('realrx','proxyrx','jointrx','laterx')):
                    result[scene]['mixed']=evaluate(grid,model['thresholds'][key],model['held'],
                                                     held_rx=True,mixed=True)
    write(dest,dict(row=row,source_only=True,seconds=perf_counter()-start,metrics=result,head=head_results))
    print('SCORED',row,result['clean']['balanced' if pairedphase else 'white_joint' if subspaces else 'learned' if centered else 'contract']['S'],flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
