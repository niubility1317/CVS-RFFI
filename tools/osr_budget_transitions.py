"""Offline, truth-last decomposition of closed proposal changes and open decision changes."""
from pathlib import Path
import json
import sys
import numpy as np


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def count(x):
    return int(np.sum(x))


def transition(y,old,n,previous,current):
    hit0,accept0=previous
    hit,accept=current
    correct0=hit0&accept0
    correct=hit&accept
    existing=y<old
    incoming=(y>=old)&(y<n)
    fixed=y>=26
    row=dict(start=old,end=n,history=count(existing),history_before=count(existing&correct0),
        history_after=count(existing&correct),retained=count(existing&correct0&correct),
        lost_by_new_wrong_proposal=count(existing&correct0&~hit),
        lost_by_rejection=count(existing&correct0&hit&~accept),
        gained_by_new_correct_proposal=count(existing&~hit0&correct),
        gained_by_acceptance=count(existing&hit0&~accept0&correct),
        incoming=count(incoming),incoming_correct_proposal=count(incoming&hit),
        incoming_before_rejected=count(incoming&~accept0),incoming_after_right=count(incoming&correct),
        incoming_after_wrong_name=count(incoming&~hit&accept),
        fixed_previous_false=count(fixed&accept0),fixed_now_false=count(fixed&accept),
        fixed_new_false=count(fixed&~accept0&accept),fixed_new_rejections=count(fixed&accept0&~accept),
        fixed_kept_false=count(fixed&accept0&accept))
    for group,subset in [('before_rejected',~accept0),('before_accepted',accept0)]:
        mask=incoming&subset
        for key,result in [('right',correct),('wrong',~hit&accept),
                           ('right_rejected',hit&~accept),('wrong_rejected',~hit&~accept)]:
            row[group+'_'+key]=count(mask&result)
    assert row['history_before']==row['retained']+row['lost_by_new_wrong_proposal']+row['lost_by_rejection']
    assert row['history_after']==row['retained']+row['gained_by_new_correct_proposal']+row['gained_by_acceptance']
    assert row['fixed_now_false']==row['fixed_kept_false']+row['fixed_new_false']
    assert row['fixed_previous_false']==row['fixed_kept_false']+row['fixed_new_rejections']
    assert row['incoming']==sum(v for k,v in row.items() if k.startswith('before_'))
    return row


def analyze(root,reference):
    st=read(root/'summary/status.json')
    assert st['complete'] and st['queries']==1728 and st['predictions']==5 and st['classifier']=='R148'
    main=st['primary']
    rows={r['n']:r for r in read(root/'summary/metrics.json') if r['arm']==main and r['subset']=='all'}
    truth=read(root.parent/reference/'private/truth.json')
    y=np.array([r['y'] for r in truth['queries']])
    ids=[r['id'] for r in truth['queries']]
    assert np.array_equal(np.bincount(y),np.full(36,48))
    out=[]
    old=0
    previous=None
    for n in (6,8,11,16,26):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert f['arms'][0]==main and list(f['names'])==truth['roster'][:n]
            mapping={v:i for i,v in enumerate(f['ids'])}
            ix=[mapping[k] for k in ids]
            current=f['pred'][ix]==y,f['scores'][ix,0]>=0.
        if previous is not None:
            row=transition(y,old,n,previous,current)
            r=rows[n]
            assert row['before_rejected_right']==round(r['joint']*row['incoming'])
            assert row['history_after']+row['incoming_after_right']==round(r['A']*r['known'])
            assert row['fixed_new_false']==r['fixed_added'] and row['fixed_new_rejections']==r['fixed_removed']
            out.append(dict(run=root.name.rsplit('-',1)[-1],arm=main,**row))
        previous=current
        old=n
    return out


if __name__=='__main__':
    print(json.dumps([r for run in sys.argv[2:] for r in analyze(Path('runs')/run,sys.argv[1])]))
