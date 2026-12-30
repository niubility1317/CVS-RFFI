"""Truth-only overlap of errors under previously frozen primary policies.

Nothing in this file produces a deployable score, gate, label or parameter.
"""
from pathlib import Path
import json
import sys
import numpy as np

STAGES=(6,8,11,16,26)


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def summarize(y,pred,n,old,votes,before,low):
    assert np.array_equal(np.bincount(y),np.full(36,48))
    assert votes.shape[0]==len(y) and votes.dtype==bool
    member=y<n
    correct=pred==y
    all_yes=np.all(votes,axis=1)
    all_no=~np.any(votes,axis=1)
    base=votes[:,0]
    known=int(member.sum())
    unknown=len(y)-known
    fixed=y>=26
    missed=all_no&correct
    shared_false=all_yes&~member
    shared_wrong=all_yes&member&~correct
    # The count bounds below hold for ANY rule that respects all unanimous votes,
    # even if every single disagreement could be resolved perfectly.
    min_loss=int(missed.sum())
    min_fa=int(shared_false.sum())
    max_a=int(correct.sum()-min_loss)
    max_c=int((member&~all_no).sum())
    joint_max=joint_base=new_correct=new_miss=new_size=None
    if before is not None:
        arriving=(y>=old)&member
        joint_max=int((arriving&correct&~before.all(1)&~all_no).sum())
        joint_base=int((arriving&correct&~before[:,0]&base).sum())
        new_correct=int((arriving&correct).sum())
        new_miss=int((arriving&missed).sum())
        new_size=int(arriving.sum())
    return dict(n=n,known=known,unknown=unknown,proposal_correct=int(correct.sum()),
            base_loss=int((~base&correct).sum()),base_false_accept=int((base&~member).sum()),
            base_wrong=int((base&member&~correct).sum()),
            missed_by_all=min_loss,unknown_accepted_by_all=min_fa,wrong_accepted_by_all=int(shared_wrong.sum()),
            low_urban_shared_missed=int((low&missed).sum()),low_urban_shared_false=int((low&shared_false).sum()),
            fixed_unknown_accepted_by_all=int((fixed&shared_false).sum()),
            missed_devices=len(np.unique(y[missed])),false_devices=len(np.unique(y[shared_false])),
            max_A=max_a/known,max_C=max_c/known,max_R=1.-min_fa/unknown,min_loss=min_loss/known,
            loss_allowed=known//50,false_allowed=unknown//10,
            necessary_ok=bool(max_c*10>=9*known and min_fa*10<=unknown and min_loss*50<=known),
            new_size=new_size,batch_closed_correct=new_correct,batch_correct_lost_by_all=new_miss,
            joint_base=joint_base,joint_max=joint_max)


def challenge(y,pred,n,votes,challenger):
    hit=pred==y
    wrong=(y<n)&~hit
    foreign=y>=n
    yes=votes.all(1)
    no=~votes.any(1)
    return dict(recovered_hits=int((hit&no&challenger).sum()),
                newly_lost_hits=int((hit&yes&~challenger).sum()),
                recovered_rejections=int((foreign&yes&~challenger).sum()),
                new_unknown_accepts=int((foreign&no&challenger).sum()),
                blocked_misidentifications=int((wrong&yes&~challenger).sum()),
                new_misidentifications=int((wrong&no&challenger).sum()))


def analyze(roots,reference):
    statuses=[read(root/'summary/status.json') for root in roots]
    assert all(t['complete'] and t['predictions']==5 and t['queries']==1728 and
               t['capsule']==statuses[0]['capsule'] and t['osr_shots']==t['classifier_shots']==20 and
               t['classifier']=='R148' for t in statuses)
    # Read truth after all submitted runs have been independently scored.
    truth=read(roots[0].parent/reference/'private/truth.json')['queries']
    ids=np.asarray([q['id'] for q in truth])
    y=np.asarray([q['y'] for q in truth])
    low=np.asarray([q['scene']=='practical_low_urban' for q in truth])
    stages=[]
    before=None
    old=0
    for n in STAGES:
        votes=[]
        for t,root in zip(statuses,roots,strict=True):
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert t['primary']==f['arms'][0] and t['arms']==list(f['arms'])
                mapping={v:i for i,v in enumerate(f['ids'])}
                assert len(mapping)==len(ids)
                ix=np.array([mapping[v] for v in ids])
                p=f['pred'][ix]
                if not votes:
                    proposal=p
                    sids=f['support_ids']
                    names=f['names']
                else:
                    assert np.array_equal(p,proposal) and np.array_equal(sids,f['support_ids'])
                    assert np.array_equal(names,f['names'])
                votes.append(f['scores'][ix,0]>=0.)
        data=np.stack(votes[:5],axis=1)
        result=summarize(y,proposal,n,old,data,before,low)
        for extra,decision in zip(roots[5:],votes[5:],strict=True):
            tag=extra.name.rsplit('-',1)[-1]
            result.update({tag+'_'+k:v for k,v in challenge(y,proposal,n,data,decision).items()})
        stages.append(result)
        old,before=n,data
    return dict(runs=[r.name for r in roots],arms=[s['primary'] for s in statuses],rows=stages)


if __name__=='__main__':
    assert len(sys.argv)>=7
    print(json.dumps(analyze([Path('runs')/run for run in sys.argv[2:]],sys.argv[1]),allow_nan=False))
