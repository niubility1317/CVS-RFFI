from base64 import b64decode
import json
from pathlib import Path
import sys

import numpy as np

run=sys.argv[1]
project=Path.cwd()
release=project/'releases'/f'{run}-release'
rt=json.loads((release/'runtime.json').read_bytes())
root=Path(rt['run_root'])
frozen=json.loads(b64decode(FROZEN_INPUT))
receipt=json.loads((root/'full_native'/'source-predictions.json').read_bytes())
ids=frozen['physical_ids']
assert frozen['status']=='PREDICTIONS_FROZEN' and not frozen['source_truth_reads'] and not frozen['target_reads']
assert len(ids)==len(set(ids))==frozen['n_packets']==300 and ids==receipt['physical_ids']
assert list(frozen['predictions'])==receipt['views']
with np.load(Path(rt['source_root'])/'V_metadata.npz',allow_pickle=False) as metadata:
    ix_by_id={x:i for i,x in enumerate(metadata['ids'].tolist())}
    pos=[ix_by_id[x] for x in ids]
    truth, rx=metadata['y'][pos],metadata['rx_i'][pos]
by_view=np.array(list(frozen['predictions'].values()))
assert by_view.shape==(7,3,300)
hit=by_view==truth[None,None,:]
gap=hit[:,1].astype(np.int8)-hit[:,2].astype(np.int8)
def paired(g):
    return dict(repaired=int((g==1).sum()),harmed=int((g==-1).sum()),net=int(g.sum()),
                by_rx=[int(g[...,rx==j].sum()) for j in np.unique(rx)])
print(json.dumps(dict(variants=frozen['variants'],n_packets=len(ids),source_truth_last=True,target_reads=0,
    correct=dict(zip(receipt['views'],hit.sum(-1).tolist(),strict=True)),six_correct=hit[1:].sum((0,2)).tolist(),
    paired=dict(zip((*receipt['views'],'six'),[*map(paired,gap),paired(gap[1:])],strict=True)),
    view_input_stats=frozen['view_input_stats'])))
