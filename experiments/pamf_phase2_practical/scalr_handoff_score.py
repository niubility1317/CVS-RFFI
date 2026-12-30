"""Score only a fully materialized handoff panel, with no caller-side fitting state."""
import numpy as np
from .io import read,write,require
from .scalr_shared_score import csv_file
from .scalr_dual_score import os_metrics,weights
from .scalr_transfer_score import open_bounds
from .scalr_verified_choice import ROSTER_ANCHORS,CONDITIONAL


def switching_curve(y,size,base,proposal,s,t):
    """At threshold h, first accept s>=h. Switch only when min(s,t)>=h as well."""
    known=y<size
    k,u=weights(y,known),weights(y,~known)
    a=(base==y).astype(float)
    b=(proposal==y).astype(float)
    # Observing the switch threshold changes correct mass, never membership.
    events=np.r_[s,np.minimum(s,t)]
    order=np.argsort(-events,kind='stable')
    ends=np.r_[np.diff(events[order])!=0,True]
    def curve(v,w):
        return np.r_[0.,np.cumsum(np.r_[v,w][order])[ends]]
    zero=np.zeros(len(s))
    good=curve(k*a,k*(b-a))
    far,accept=curve(u,zero),curve(k,zero)
    area=100*float(np.diff(far)@(.5*(good[:-1]+good[1:])))
    feasible=(accept>=.9-1.e-12)&(good>=k@b-.02-1.e-12)
    return dict(OSCR=area,A_at10=100*max(good[far<=.1+1.e-12]),max_R=100*(1-min(far[feasible])))


def separation_scores(y,names,logits,winners):
    """Compare only frozen same-packet rankings. No operating threshold is fitted."""
    from scipy.stats import rankdata
    def area(a,b):
        if not len(a) or not len(b):
            return None
        ranks=rankdata(np.r_[a,b],method='average')
        return 100*(ranks[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
    size=len(names)
    known=y<size
    groups=dict(known=known,old=y<6,new=(y>=6)&known,unknown=~known)
    by_name=np.argsort(names)
    for k,v in logits.items():
        order=by_name[np.argsort(-v[:,by_name],axis=1,kind='stable')]
        pred=order[:,0]
        require(np.array_equal(pred,winners[k]),'Saved class scores predict a different name')
        z=(v-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(min=1.e-8)
        i=np.arange(len(y))
        gap=z[i,pred]-z[i,order[:,1]]
        correct=y==pred
        roc=area(gap[known],gap[~known])
        stability=area(gap[correct],gap[known&~correct])
        for role,mask in groups.items():
            if not mask.any():
                continue
            r=i[mask]
            row=dict(classes=size,arm=k,group=role,count=len(r),median_gap=float(np.median(gap[r])),
                     gap_auc=roc,correct_auc=stability)
            if role=='unknown':
                yield dict(row,top1=None,top2=None,top5=None,truth_gap=None,same_group_error=None,cross_error=None)
                continue
            truth=y[r]
            pos=(order[r]==truth[:,None]).argmax(1)
            competitor=np.where(pos==0,order[r,1],order[r,0])
            same=(truth<6)==(pred[r]<6)
            yield dict(row,top1=int((pos==0).sum()),top2=int((pos<2).sum()),top5=int((pos<5).sum()),
                       truth_gap=float(np.median(z[r,truth]-z[r,competitor])),
                       same_group_error=int(((pos>0)&same).sum()),cross_error=int((~same).sum()))


def score(cfg,root):
    require(read(root/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Incomplete handoff')
    truth=read(root.parent/cfg['open_source']/'private/truth.json')
    refs={t['id']:t for t in truth['queries']}
    out=root/'results'
    out.mkdir()
    scores,roles,deltas,trace,slices=[],[],[],[],[]
    geometry=[]
    conditional=CONDITIONAL
    if cfg['solver']=='robust_handoff':
        from .scalr_robust_handoff import HOLD
        conditional={**CONDITIONAL,**HOLD}
        controls=['raw','orig_direct','originals','route_agreement','route_strict','hold_consensus','hold_dominant']
    elif cfg['solver'] in ('live_handoff','cached_handoff','phase_handoff','delayed_handoff'):
        controls=['raw','orig_direct','originals','route_agreement','route_strict','route_selective']
    else:
        controls=['raw','guarded','background','bg_direct']
        if 'prefix_evidence' in cfg['arms']:
            controls.extend(['prefix_evidence','pe_direct','spectral_domain'])
        if 'originals' in cfg['arms']:
            controls.extend(['originals','orig_direct','route_selective','route_strict','route_agreement',
                             'roster_prefix','roster_raw_direct'])
        if 'hold_consensus' in cfg['arms']:
            controls.extend(['latest_agreement','latest_selective','latest_strict','hold_consensus'])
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
                if cfg['solver'] in ('cached_handoff','phase_handoff') and tag=='R220':
                    record=dict(zip(('raw','orig_direct','originals'),f['class_scores'],strict=True))
                    geometry.extend(separation_scores(y,f['names'],record,p))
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
                values=os_metrics(y,size,decision,s[key])
                if key in conditional:
                    base,other=conditional[key]
                    require(np.array_equal(s[key],s[base]) and np.array_equal(decision,
                            np.where((s[base]>=0)&(s[other]>=0),p[other],p[base])),'Bad switch')
                    values.update(switching_curve(y,size,p[base],p[other],s[base],s[other]))
                else:
                    values.update(open_bounds(y,size,decision,s[key]))
                scores.append(dict(meta,**values))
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
    if cfg['solver'] in ('cached_handoff','phase_handoff'):
        require(len(geometry)==45,'Incomplete registered class separation report')
        csv_file(out,'separation.csv',geometry)
    write(out/'verdict.json',dict(status='SCORED',rows=len(scores),stages=len(cfg['sessions']),
          verifiers=len(cfg['verifiers']),queries=len(refs),policies=len(cfg['arms']),threshold=0,
          membership_mismatches=0))


def compare_offline(cfg,root):
    """Read the batch reference only after all B1 decisions have been made immutable."""
    require(read(root/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Live predictions must be frozen')
    prior=root.parent/cfg['backcheck']
    require(read(prior/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Missing frozen reference')
    rows=[]
    for tag in cfg['verifiers']:
        for n in cfg['sessions']:
            f=f'{tag}-{n+6}.npz'
            with np.load(root/'replay'/f,allow_pickle=False) as a,np.load(prior/'replay'/f,allow_pickle=False) as b:
                require(all(np.array_equal(a[k],b[k]) for k in ('names','ids','sid')),'Unpaired comparison')
                first,other=list(a['policies']),list(b['policies'])
                current,baseline=a['winners'],b['winners']
                scores,ref=a['scores'],b['scores']
            for method in first:
                i,j=first.index(method),other.index(method)
                u,v=current[i],baseline[j]
                s,t=scores[i],ref[j]
                equal=u==v
                rows.append(dict(verifier=tag,classes=n+6,arm=str(method),count=len(u),
                        name_changes=int((~equal).sum()),accept_changes=int(((s>=0)!=(t>=0)).sum()),
                        accepted_name_changes=int((~equal&(s>=0)&(t>=0)).sum()),
                        same_name_max_difference=float(np.abs(s[equal]-t[equal]).max(initial=0.))))
    csv_file(root/'results','batch_check.csv',rows)
