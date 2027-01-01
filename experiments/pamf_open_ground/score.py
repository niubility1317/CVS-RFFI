"""A separate CPU process after the complete source-only seven-view prediction."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from .metrics import evaluate
from .source import ground_context, source_rows, read, require, write


def run(row, *, stored=None):
    tic = perf_counter()
    root = Path.cwd()
    out = root.parents[1]/'runs'/root.name.removesuffix('-release')/row
    pred_dir=out if stored is None else stored
    done, model = read(pred_dir/'predicted.json'),read(pred_dir/'freeze.json')
    require(done['row']==model['row']==row and len(done['views'])==7,'Incomplete source predictions')
    _,c,files = ground_context(root.parents[1])
    _,order,_,_ = source_rows(files,c,'V')
    original=row.startswith('original_')
    if original:
        from .original import ROWS, REUSE, SOURCE_RUN
        expected_source=REUSE if row==ROWS[0] else None
        require(row in ROWS and model['source']==SOURCE_RUN and model['base_updates']==0 and
                model['seed']==int(row.split('_')[1]) and model['prediction_source']==expected_source and
                not model['held'] and model['trained']==list(range(6)),'Incorrect E50 prediction source')
        if expected_source:
            pred_dir=out.parent.parent/REUSE
    result = {}
    for scene,size in done['views']:
        n = size//90
        expected = order[:,:,:n].ravel()
        with np.load(pred_dir/(scene+'.npz'),allow_pickle=False) as f:
            require(size==len(expected) and np.array_equal(f['ids'],np.asarray(c['role_ids']['V'])[expected]),
                    'Wrong source validation IDs')
            ok = f['pred'].reshape(5,3,6,n)==np.arange(6)[None,None,:,None]
            result[scene] = dict(closed=float(ok.mean()),closed_rx=ok.mean((1,2,3)).tolist(),
                                 closed_day=ok.mean((0,2,3)).tolist(),closed_tx=ok.mean((0,1,3)).tolist())
            for key in (['native'] if original else sorted(set(f.files)-{'pred','ids'})):
                result[scene][key] = evaluate(f[key].reshape(15,6,n,-1),model['thresholds'][key],model['held'])
            if 'initial_tau' in model and 'native' in f:
                result[scene]['parent_tau']=evaluate(f['native'].reshape(15,6,n,-1),model['initial_tau'],model['held'])
    write(out/'complete.json',dict(row=row,source_only=True,seconds=perf_counter()-tic,metrics=result))
    key='native' if original or 'fp' not in result['clean'] else 'fp'
    print('SCORED',row,result['clean'][key]['S'],result['clean'][key]['auc'],flush=True)


if __name__=='__main__':
    run(sys.argv[1])
