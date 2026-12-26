"""DURA scoring only. Run from the r24 release after all cases have been scored."""
import csv
import sys
import json
import numpy as np
from pathlib import Path as P
cfg=json.loads(P('configs/osr_revocation.json').read_text('utf8'))
runs=P('../../runs')
root=runs/cfg['run_id']
assert json.loads((root/'summary/status.json').read_text())['complete']
truth=json.loads((runs/cfg['reference_run']/'private/truth.json').read_text())
idx={v['id']:v['y'] for v in truth['queries']}
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['n','arm','role','loss','batch_won','direct','batch_won_direct','true_won','true_won_direct'])
prev=None
for i,n in enumerate(cfg['stages']):
 with np.load(root/'osr'/f'pred-{n}.npz') as g, np.load(runs/cfg['classifier_ref']/'dura'/f'pred-{n}.npz') as f:
  assert np.array_equal(f['ids'],g['ids'])
  s=g['score']>=0
  if i:
   assert np.array_equal(ids,g['ids'])
   y=np.array([idx[k] for k in ids])
   win=g['evidence'][:,n:].argmax(1)
   hit=f['y']==y
   for j in (5,6,7):
    loss=s[:,4]&~s[:,j]
    last=cfg['stages'][i-1]
    for label,which in [('fixed',y>=26),('old',hit&(y<last)),('new',hit&(y>=last)),('wrong',(y<n)&~hit)]:
     z=loss&which; now=z&prev[:,j]
     writer.writerow([n,g['arms'][j],label,*[x.sum() for x in [z,z&(win>=last),now,now&(win>=last),z&(win==y),now&(win==y)]]])
  prev=s;ids=g['ids']
