"""Truth-side aggregates for immutable full WiSig predictions. No query fitting."""
import json
from pathlib import Path
import sys

import numpy as np

from osr_pown_pair_analysis import (ARMS, STAGES, RUNS, REFERENCE, SEED, REPS, read,
                                   packet_row, estimates, sample_weights, tx_draws, paired, compare)

OLD={'14-10','14-7','20-15','20-19','6-15','8-20'}
FIRST_GROUP={81:('tonePair',0),82:('tonePair',.01),83:('halfRandG',0),84:('halfRandG',.01)}
SECOND_GROUP={85:('fullRandG',0),86:('fullRandG',.01),87:('joint54',0),88:('joint54',.01)}
CHANNEL_GROUP={93:('sOnly',0),94:('sOnly',.01)}
GEOMETRY_GROUP={98:('axis162',0),99:('axis162',.01)}
CONTROL_GROUP={101:('repl',0),102:('brepel',0),103:('mix0',0),104:('ex432',0)}
COMBINED_NAMES=('toneB100','stableB100','blendB100','toneB50',
                'stableB50','blendB50','stableB0','blendB0')
COMBINED_GROUP={110+2*j+k:(m,fraction) for j,m in enumerate(COMBINED_NAMES)
                for k,fraction in enumerate((0,.01))}


def combination_controls(i):
    # Match either generator or native boundary strength. The original toneB0 is R306/307.
    name,portion=COMBINED_GROUP[i]
    style,dose=name.rsplit('B',1)
    refs=[102]
    for n,(method,readout) in COMBINED_GROUP.items():
        a,b=method.rsplit('B',1)
        if n!=i and readout==portion and (a==style or b==dose):
            refs.append(n)
    return tuple(refs)


JAN2='20270102-phase2-pamf-radio-open-wisig-s2026092701-r'
ROLES=('spreadBase','spreadSwap','spreadKeep','spreadBoth',
       'fieldBase','fieldSwap','fieldKeep','fieldBoth')
ROLE_GROUP={130+j:(name,0) for j,name in enumerate(ROLES)}
PROFILES=('toneFirst16','toneMatch16','fieldFirst16','fieldMatch16',
          'toneFirst4','toneMatch4','fieldFirst4','fieldMatch4')
PROFILE_GROUP={144+j:(name,0) for j,name in enumerate(PROFILES)}
JOINT=('toneFlip4', 'toneBand4', 'fieldFlip4', 'fieldBand4', 'toneFlip16', 'toneBand16', 'fieldFlip16', 'fieldBand16')
JOINT_GROUP={154+j:(name,0) for j,name in enumerate(JOINT)}
RANK=('toneColPair', 'toneColTail', 'fieldColPair', 'fieldColTail', 'toneColPairGuard', 'toneColTailGuard', 'fieldColPairGuard', 'fieldColTailGuard')
RANK_GROUP={164+j:(name,0) for j,name in enumerate(RANK)}
SWITCH=('tonePoolRank', 'tonePoolBoth', 'fieldPoolRank', 'fieldPoolBoth', 'toneSceneRank', 'toneSceneBoth', 'fieldSceneRank', 'fieldSceneBoth')
SWITCH_GROUP={174+j:(name,0) for j,name in enumerate(SWITCH)}
MANY=('toneManyRaw', 'toneManyDelta', 'fieldManyRaw', 'fieldManyDelta', 'toneMixManyRaw', 'toneMixManyDelta', 'fieldMixManyRaw', 'fieldMixManyDelta')
MANY_GROUP={186+j:(name,0) for j,name in enumerate(MANY)}
REPEAT=('toneChanFixed', 'tonePackFixed', 'fieldChanFixed', 'fieldPackFixed', 'toneChanCycle', 'tonePackCycle', 'fieldChanCycle', 'fieldPackCycle')
REPEAT_GROUP={198+j:(name,0) for j,name in enumerate(REPEAT)}
HARMONIC=('toneHPool', 'toneHRole', 'fieldHPool', 'fieldHRole', 'toneHViewPool', 'toneHViewRole', 'fieldHViewPool', 'fieldHViewRole')
HARMONIC_GROUP={210+j:(name,0) for j,name in enumerate(HARMONIC)}
TWENTY=('toneCross20Lite', 'toneCross20Full', 'fieldCross20Lite', 'fieldCross20Full', 'toneDay20Lite', 'toneDay20Full', 'fieldDay20Lite', 'fieldDay20Full')
TWENTY_GROUP={222+j:(name,0) for j,name in enumerate(TWENTY)}
TRAJECTORY=('tonePath20Lite', 'tonePath20Full', 'fieldPath20Lite', 'fieldPath20Full', 'toneStay20Lite', 'toneStay20Full', 'fieldStay20Lite', 'fieldStay20Full')
TRAJECTORY_GROUP={234+j:(name,0) for j,name in enumerate(TRAJECTORY)}
NOISE=('toneUSingleLite', 'toneUSingleFull', 'fieldUSingleLite', 'fieldUSingleFull', 'toneUPairLite', 'toneUPairFull', 'fieldUPairLite', 'fieldUPairFull')
NOISE_GROUP={246+j:(name,0) for j,name in enumerate(NOISE)}
FINE=('toneCenter10', 'toneCenter40', 'fieldCenter10', 'fieldCenter40', 'toneOrtho10', 'toneOrtho40', 'fieldOrtho10', 'fieldOrtho40')
FINE_GROUP={258+j:(name,0) for j,name in enumerate(FINE)}
KEEP=('toneZeroKeep', 'toneZeroSwap', 'fieldZeroKeep', 'fieldZeroSwap', 'toneOrbitKeep', 'toneOrbitSwap', 'fieldOrbitKeep', 'fieldOrbitSwap')
KEEP_GROUP={270+j:(name,0) for j,name in enumerate(KEEP)}
CROSS_GROUP={138:('pOwn54_then_brepel',0),139:('brepel_then_pOwn54',0)}
PREFIX='20270101-phase2-pamf-radio-open-wisig-s2026092701-r'


def registration(y,states):
    """Compare each physical packet before and after the first authorized enrollment."""
    outcomes=[]
    last=None
    for n in STAGES:
        pred,scores=states[n]
        if last is not None:
            mask=(y>=last)&(y<n)
            prior=states[last][1]<0
            correct=pred==y
            passed=scores>=0
            assert mask.sum()==(n-last)*48
            outcomes.append(dict(n=n,count=int(mask.sum()),pre_R=int((mask&prior).sum()),
                post_B=int((mask&correct).sum()),post_A=int((mask&correct&passed).sum()),
                post_lost=int((mask&correct&~passed).sum()),both=int((mask&prior&correct&passed).sum())))
        last=n
    assert sum(r['count'] for r in outcomes)==960
    return outcomes


def initial(y,pred,score,roster):
    """Only the six original devices are registered. All other 30 are real radios."""
    assert len(roster)==len(set(roster))==36 and set(roster[:6])==OLD
    assert np.array_equal(np.bincount(y,minlength=36),np.full(36,48))
    accepted=score>=0
    correct=pred==y
    known=y<6
    assert np.all((pred>=0)&(pred<6))
    counts=dict(known=int(known.sum()),unknown=int((~known).sum()),
                good=int((known&accepted&correct).sum()),wrong=int((known&accepted&~correct).sum()),
                denied=int((known&~accepted).sum()),lost=int((known&correct&~accepted).sum()),
                false=int((~known&accepted).sum()),rejected=int((~known&~accepted).sum()),
                future=int(((y>=6)&(y<26)&~accepted).sum()),permanent=int(((y>=26)&~accepted).sum()))
    assert counts['good']+counts['wrong']+counts['denied']==288
    assert counts['false']+counts['rejected']==1440 and counts['future']+counts['permanent']==counts['rejected']
    devices=[]
    for i in range(6,36):
        mask=(y==i)&accepted
        votes=np.bincount(pred[mask].astype(int),minlength=6)
        devices.append(dict(tx=roster[i],role='future' if i<26 else 'permanent',queries=48,
                            accepted=int(mask.sum()),rejected=int(48-mask.sum()),votes=votes.tolist()))
    return dict(counts=counts,devices=devices)


def analyze(root,group):
    matched={i:SECOND_GROUP[i] for i in (87,88)} if 93 in group else {}
    if 98 in group:
        matched=CHANNEL_GROUP
    if 101 in group:
        matched={87:SECOND_GROUP[87],93:CHANNEL_GROUP[93],98:GEOMETRY_GROUP[98]}
    if 110 in group or 130 in group or 138 in group or 144 in group:
        matched={102:CONTROL_GROUP[102]}
    if 154 in group:
        matched={102:CONTROL_GROUP[102],**{i:PROFILE_GROUP[i] for i in range(144,148)}}
    if 164 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    if 174 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    if 186 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    if 198 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    if 210 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    if 222 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    if 234 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    if 246 in group or 258 in group or 270 in group:
        matched={102:CONTROL_GROUP[102],138:CROSS_GROUP[138],158:JOINT_GROUP[158],160:JOINT_GROUP[160]}
    names={**RUNS,**{i:(JAN2 if 130<=i<=277 else PREFIX)+str(i) for i in (*matched,*group)}}
    methods={305:('E50',0),306:('pOwn54',0),307:('pOwn54',.01),**matched,**group}
    status={i:read(root/r/'summary/status.json') for i,r in names.items()}
    for i,r in status.items():
        assert r['complete'] and r['queries']==1728 and r['predictions']==5 and r['primary']=='held_utility'
        assert r['capsule']==status[305]['capsule'] and r['split_ids']==status[305]['split_ids']
        cost=r['costs']
        assert cost['run']==names[i] and (cost['ground'],cost['open_fraction'])==methods[i]
    rows={}
    ids=None
    for n in STAGES:
        sig,control=packet_row(root/names[305],status[305],n)
        assert ids is None or ids==sig[0]
        ids=sig[0]
        rows[n]={i:packet_row(root/names[i],status[i],n,sig)[1] for i in names if i!=305}
        rows[n][305]=control
    # All arms and all five stages are complete and exactly aligned before truth is joined.
    truth=read(root/REFERENCE/'private/truth.json')
    lookup={r['id']:r['y'] for r in truth['queries']}
    assert set(ids)==set(lookup) and tuple(truth['roster'][:26])==sig[1]
    y=np.asarray([lookup[z] for z in ids])
    weights=np.vstack((np.ones(36),sample_weights(np.random.default_rng(SEED),REPS)))
    actual={i:{(r['arm'],r['n']):r for r in read(root/name/'summary/metrics.json') if r['subset']=='all'}
            for i,name in names.items()}
    out=dict(runs=names,initial_known=truth['roster'][:6],seed=SEED,draws=REPS,
             initial=[],registration=[],estimates=[],deltas=[])
    for arm,key in ARMS.items():
        effects={}
        for i in names:
            s={n:rows[n][i][arm] for n in STAGES}
            out['initial'].append(dict(run=i,arm=arm,**initial(y,*s[6],truth['roster'])))
            out['registration'].extend(dict(run=i,arm=arm,**r) for r in registration(y,s))
            for n in STAGES:
                block=tx_draws(y,n,*s[n],weights)
                assert all(abs(a[0]-actual[i][key,n][k])<1e-9 for k,a in block.items())
                effects[i,n]=block
            effects[i,0]={k:np.mean([effects[i,n][k] for n in STAGES],axis=0) for k in block}
            for n in (6,0):
                out['estimates'].append(dict(run=i,arm=arm,n=n,metrics=estimates(effects[i,n])))
        for i in group:
            before=(305,306 if methods[i][1]==0 else 307)
            if methods[i][1]:
                before=(*before,i-1)
                assert all(np.array_equal(rows[n][i-1][arm][0],rows[n][i][arm][0]) for n in STAGES)
            if i in (87,88):
                before=(*before,i-2)
            if i in (93,94):
                before=(*before,i-6)
            if i in (98,99):
                before=(*before,i-5)
            if i in CONTROL_GROUP:
                before=(*before,*{101:(87,93,98),102:(101,),103:(101,102),104:(101,103)}[i])
            if i in COMBINED_GROUP:
                before=(*before,*combination_controls(i))
            if i in ROLE_GROUP:
                # A bit toggles the generator, the teacher, or the exchange task.
                before=(*before,102,*(130+((i-130)^b) for b in (1,2,4)))
            if i in PROFILE_GROUP:
                before=(*before,102,*(144+((i-144)^b) for b in (1,2,4)))
            if i in JOINT_GROUP:
                # Same waveform family, original screening reference and identical 1/16 strength.
                ref=144+((i-154)&2)
                before=(*before,102,ref,ref+1,*(154+((i-154)^b) for b in (1,2,4)))
            if i in RANK_GROUP:
                # Same 16-proposal Flip input. Bits toggle concentration, family, and protection.
                ref=158+((i-164)&2)
                before=(*before,102,138,ref,*(164+((i-164)^b) for b in (1,2,4)))
            if i in SWITCH_GROUP:
                # Paired role loss, waveform family and matched registration condition.
                ref=158+((i-174)&2)
                before=(*before,102,138,ref,*(174+((i-174)^b) for b in (1,2,4)))
            if i in MANY_GROUP:
                # Same 16-proposal Flip input. Bits toggle centering, waveform family and inclusion of real support.
                ref=158+((i-186)&2)
                before=(*before,102,138,ref,*(186+((i-186)^b) for b in (1,2,4)))
            if i in REPEAT_GROUP:
                # Same 16-proposal Flip input. Bits toggle packet donors, waveform family and support rotation.
                ref=158+((i-198)&2)
                before=(*before,102,138,ref,*(198+((i-198)^b) for b in (1,2,4)))
            if i in HARMONIC_GROUP:
                # Same 16-proposal Flip input. Bits toggle role grouping, waveform family and internal branch supervision.
                ref=158+((i-210)&2)
                before=(*before,102,138,ref,*(210+((i-210)^b) for b in (1,2,4)))
            if i in TWENTY_GROUP:
                # Same 16-proposal Flip input. Bits toggle auxiliary strength, waveform family and same source receiver.
                ref=158+((i-222)&2)
                before=(*before,102,138,ref,*(222+((i-222)^b) for b in (1,2,4)))
            if i in TRAJECTORY_GROUP:
                # Same 16-proposal Flip input. Bits toggle pOwn54 strength, waveform family and admission history.
                ref=158+((i-234)&2)
                before=(*before,102,138,ref,*(234+((i-234)^b) for b in (1,2,4)))
            if i in NOISE_GROUP:
                # Same 16-proposal Flip input. Bits toggle pOwn54 strength, waveform family and single or paired U residuals.
                ref=158+((i-246)&2)
                before=(*before,102,138,ref,*(246+((i-246)^b) for b in (1,2,4)))
            if i in FINE_GROUP:
                # Matched waveform, auxiliary weight and projection in a common HPool training recipe.
                ref=158+((i-258)&2)
                before=(*before,102,138,ref,*(258+((i-258)^b) for b in (1,2,4)))
            if i in KEEP_GROUP:
                # Toggle swap pressure, waveform and rotations in the full cross-receiver K20 recipe.
                ref=158+((i-270)&2)
                before=(*before,102,138,ref,*(270+((i-270)^b) for b in (1,2,4)))
            if i in CROSS_GROUP:
                fixed=306 if i==138 else 102
                assert all(np.array_equal(rows[n][fixed][arm][0],rows[n][i][arm][0]) for n in STAGES)
                before=(*before,102,277-i)
            for ref in before:
                for n in (*STAGES,0):
                    changes=compare(y,n,rows[n][ref][arm],rows[n][i][arm]) if n else None
                    out['deltas'].append(dict(run=i,before=ref,arm=arm,n=n,
                        metrics=paired(effects[ref,n],effects[i,n]),changes=changes))
    return out


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1]),{81:FIRST_GROUP,85:SECOND_GROUP,93:CHANNEL_GROUP,98:GEOMETRY_GROUP,101:CONTROL_GROUP,110:COMBINED_GROUP,130:ROLE_GROUP,138:CROSS_GROUP,144:PROFILE_GROUP,154:JOINT_GROUP,164:RANK_GROUP,174:SWITCH_GROUP,186:MANY_GROUP,198:REPEAT_GROUP,210:HARMONIC_GROUP,222:TWENTY_GROUP,234:TRAJECTORY_GROUP,246:NOISE_GROUP,258:FINE_GROUP,270:KEEP_GROUP}[int(sys.argv[2])]),allow_nan=False))
