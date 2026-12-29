"""A separate CPU process after the complete source-only seven-view prediction."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from .metrics import evaluate
from .source import ground_context, source_rows, read, require, write


def run(row):
    tic = perf_counter()
    root = Path.cwd()
    out = root.parents[1]/'runs'/root.name.removesuffix('-release')/row
    done, model = read(out/'predicted.json'),read(out/'freeze.json')
    require(done['row']==model['row']==row and len(done['views'])==7,'Incomplete source predictions')
    _,c,files = ground_context(root.parents[1])
    _,order,_,_ = source_rows(files,c,'V')
    result = {}
    for scene,size in done['views']:
        n = size//90
        expected = order[:,:,:n].ravel()
        with np.load(out/(scene+'.npz'),allow_pickle=False) as f:
            require(size==len(expected) and np.array_equal(f['ids'],np.asarray(c['role_ids']['V'])[expected]),
                    'Wrong source validation IDs')
            ok = f['pred'].reshape(5,3,6,n)==np.arange(6)[None,None,:,None]
            result[scene] = dict(closed=float(ok.mean()),closed_rx=ok.mean((1,2,3)).tolist(),
                                 closed_day=ok.mean((0,2,3)).tolist(),closed_tx=ok.mean((0,1,3)).tolist())
            for key in sorted(set(f.files)-{'pred','ids'}):
                result[scene][key] = evaluate(f[key].reshape(15,6,n,-1),model['thresholds'][key],model['held'])
    write(out/'complete.json',dict(row=row,source_only=True,seconds=perf_counter()-tic,metrics=result))
    print('SCORED',row,result['clean']['fp']['S'],result['clean']['fp']['auc'],flush=True)


if __name__=='__main__':
    run(sys.argv[1])
