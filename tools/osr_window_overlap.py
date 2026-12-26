"""Post-score overlap and within-record winner stability. Run from the r26 release."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

cfg = json.loads(Path('configs/osr_window.json').read_text('utf8'))
root = Path('../../runs')/cfg['run_id']
assert json.loads((root/'summary/status.json').read_text())['complete']
truth = json.loads((root.parent/cfg['reference_run']/'private/truth.json').read_text())
lookup = {r['id']:r['y'] for r in truth['queries']}
roster = truth['roster']
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['n','tx','count','all_dynamic_accept','any_dynamic_accept','always_all_dynamic',
                 'all_global_accept','winner_agreement','agreement_and_always','modal_winner','modal_count'])
for i,n in enumerate(cfg['stages']):
    with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
        if not i:
            ids = f['ids']
            y = np.array([lookup[k] for k in ids])
            always = np.ones(len(ids),bool)
        assert np.array_equal(ids,f['ids']) and str(f['split'])==cfg['splits'][i]
        accept = f['score']>=0
        dynamic = accept[:,1::2]
        always &= dynamic.all(1)
        win = f['evidence'].reshape(len(y),4,n).argmax(2)
        agree = (win==win[:,:1]).all(1)
        for c in range(cfg['stages'][-1],len(roster)):
            mask = y==c
            flags = [dynamic.all(1),dynamic.any(1),always,accept[:,::2].all(1),agree,agree&always]
            counts = np.bincount(win[mask&agree&always,0],minlength=n)
            writer.writerow([n,roster[c],int(mask.sum()),*[int(v[mask].sum()) for v in flags],
                             roster[counts.argmax()] if counts.sum() else '',int(counts.max())])
