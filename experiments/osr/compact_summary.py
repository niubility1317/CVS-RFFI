"""Ground-side export of frozen aggregate means only. No signal dataset is opened."""
from pathlib import Path
import sys

import numpy as np

from experiments.pamf_phase2_practical.io import read, require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .compact_bank import KEYS, WIDTHS, SPACE


def collect(path):
    parts=[]
    with np.load(path,allow_pickle=False) as f:
        for route in ('raw','restored'):
            for key,dim in zip(KEYS,WIDTHS):
                value=f[f'C8_{key}_mean_{route}']
                require(value.shape==(dim,) and np.isfinite(value).all() and
                        np.linalg.norm(value)<=1.00001,'Wrong C8 aggregate')
                parts.append(value)
    return np.concatenate(parts).astype('f')


def main(config):
    cfg,_,root=runtime(config)
    directory=root.parent/cfg['parent']/'sources'/f"s{cfg['seed']}"
    info=read(directory/'source_selection.json')
    done=read(directory/'suite_source_complete.json')
    require(done['model_seed']==cfg['seed'] and done['status']=='R42_SOURCE_READY'
            and info['status']=='SOURCE_FROZEN' and info['target_eligible']
            and all(info[k]==0 for k in ('target_reads','query_reads','U_truth_reads',
                                           'F_updates','G_updates','source_new_optimizer_updates')),
            'Wrong frozen feature origin')
    origin=collect(directory/'source_orbit_cca.npz')
    with (root/'aggregate.npz').open('xb') as f:
        np.savez(f,origin=origin,space=SPACE,seed=cfg['seed'])
    print('AGGREGATE_ONLY',origin.shape,origin.nbytes,(root/'aggregate.npz').stat().st_size,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
