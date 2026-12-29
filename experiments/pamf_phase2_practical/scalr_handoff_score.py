"""Score only a fully materialized handoff panel, with no caller-side fitting state."""
import numpy as np
from .io import read,write,require
from .scalr_shared_score import csv_file
from .scalr_dual_score import os_metrics
from .scalr_transfer_score import open_bounds
from .scalr_verified_choice import ROSTER_ANCHORS


def score(cfg,root):
    require(read(root/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Incomplete handoff')
    truth=read(root.parent/cfg['open_source']/'private/truth.json')
    refs={t['id']:t for t in truth['queries']}
    out=root/'results'
    out.mkdir()
    scores,roles,deltas,trace,slices=[],[],[],[],[]
    controls=['raw','guarded','background','bg_direct']
    if 'prefix_evidence' in cfg['arms']:
        controls.extend(['prefix_evidence','pe_direct','spectral_domain'])
    if 'originals' in cfg['arms']:
        controls.extend(['originals','orig_direct','route_selective','route_strict','route_agreement',
                         'roster_prefix','roster_raw_direct'])
    for tag in cfg['verifiers']:
        prior={}
        for n in cfg['sessions']:
            size=n+6
            cut={0:6,5:6,10:11,20:16}[n]
            with np.load(root/'replay'/f'{tag}-{size}.npz',allow_pickle=False) as f:
                require(set(f['ids'])==set(refs) and f['names'].tolist()==truth['roster'][:size],
                        'Mismatched score reference')
                rows=[refs[i] for i in f['ids']]
                y=np.array([r['y'] for r in rows])
                p,s=dict(zip(f['policies'],f['winners'],strict=True)),dict(zip(f['policies'],f['scores'],strict=True))
            known=y<size
            fixed=y>=26
            roles_by_mask=dict(old=y<6,history=(y>=6)&(y<cut),batch=(y>=cut)&known,
                               future=(y>=size)&(y<26),permanent=fixed)
            for key in cfg['arms']:
                meta=dict(verifier=tag,classes=size,arm=key)
                decision=p[key]
                take=s[key]>=0
                hit=decision==y
                good=take&hit
                scores.append(dict(meta,**os_metrics(y,size,decision,s[key]),**open_bounds(y,size,decision,s[key])))
                for label,mask in roles_by_mask.items():
                    if mask.any():
                        roles.append(dict(meta,group=label,count=int(mask.sum()),received=int(take[mask].sum()),
                            correct=int(hit[mask].sum()),accepted_correct=int(good[mask].sum())))
                for control in controls:
                    base=s[control]>=0
                    passed=(p[control]==y)&base
                    deltas.append(dict(meta,control=control,
                        gain=int((good&~passed).sum()),lost=int((passed&~good).sum()),
                        fa_added=int((~known&take&~base).sum()),fa_removed=int((~known&base&~take).sum()),
                        changed_known=int((known&(base!=take)).sum()),
                        changed_unknown=int((~known&(base!=take)).sum()),
                        renames=int((base&take&(decision!=p[control])).sum())))
                if key in prior:
                    old,formerly_good=prior[key]
                    enroll=roles_by_mask['batch']
                    trace.append(dict(meta,permanent=int(fixed.sum()),new_false=int((fixed&take&~old).sum()),
                        fixed_false=int((fixed&~take&old).sum()),previously_rejected=int((enroll&~old).sum()),
                        registered_correct=int((enroll&~old&good).sum()),batch=int(enroll.sum()),
                        retained=int((formerly_good&good).sum()),previous=int(formerly_good.sum())))
                prior[key]=take,good
                for axis in ('day','scene'):
                    vals=np.asarray([r[axis] for r in rows])
                    for val in np.unique(vals):
                        sub=vals==val
                        count_known=int((sub&known).sum())
                        count_unknown=int((sub&~known).sum())
                        slices.append(dict(meta,axis=axis,value=str(val),known=count_known,unknown=count_unknown,
                            correct_accept=int(good[sub].sum()),false_accept=int((sub&~known&take).sum())))
                if key in ROSTER_ANCHORS:
                    require(np.array_equal(s[key],s[ROSTER_ANCHORS[key]]),'Changed base score')
                if key.startswith('choose_') or key=='route_held':
                    require(np.array_equal(s[key],s['guarded']),'Changed incumbent acceptance')
    for key,records in [('summary',scores),('roles',roles),('changes',deltas),('trace',trace),('slices',slices)]:
        csv_file(out,key+'.csv',records)
    require(len(scores)==len(cfg['arms'])*len(cfg['sessions'])*len(cfg['verifiers']),'Wrong panel size')
    write(out/'verdict.json',dict(status='SCORED',rows=len(scores),stages=len(cfg['sessions']),
          verifiers=len(cfg['verifiers']),queries=len(refs),policies=len(cfg['arms']),threshold=0,
          membership_mismatches=0))
