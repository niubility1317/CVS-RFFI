"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from experiments.osr.pair_interaction import ARMS
from experiments.osr import cohort_agreement as prior, identity_mixture as mix, pair_interaction as gate
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(s,a,b):
    n,m=int(a.sum()),int(b.sum())
    if not n or not m:
        return ''
    return (rankdata(np.r_[s[a],s[b]])[:n].sum()-n*(n+1)/2)/(n*m)


def parts(p,mass):
    n=p.shape[-1]
    pos,neg=mass
    L=np.log((pos+n**-3)/(neg+n**-3))
    G=gate.interaction(L)
    diag=(p*p)@L.diagonal()
    total=((p@L)*p).sum(-1)
    pure=((p@G)*p).sum(-1)
    x,y=np.triu_indices(n,1)
    pair_p=2*p[...,x]*p[...,y]
    off=pair_p.sum(-1)
    assert np.all(off>0)
    return np.stack([total,diag,total-pure-diag,pure,off,pure/off],axis=-1)


def main(config,matched,by_omit):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='pair_interaction' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    prev=root.parent/cfg['agreement_ref']
    assert read(prev/'summary/status.json')['complete']
    out=csv.writer(sys.stdout,lineterminator='\n')
    if by_omit:
        out.writerow(['n','subset','omit_index','positive_count','pseudo_count','real_count',
                      'pseudo_auc','fixed_auc','gap','pseudo_mean','real_mean',
                      'positive_mean','top_pseudo','before_top_known'])
    elif matched:
        out.writerow(['n','subset','term','positive_mean','self_removed_mean','unseen_mean',
                      'within_win','masked_auc','real_auc','negative_auc','known_records','unknown_records'])
    else:
        out.writerow(['n','panel','folds','group','term','positive','negative','gap','signed_win',
                  'ref_count','other_count'])
    terms=['full','diagonal','additive_off','pure','distinct_mass','conditional_pair']
    for n in cfg['stages']:
        model=gate.Membership.load(root/'osr'/f'state-{n}.npz')
        state=model.gate
        held=mix.observations(state.x,state.params['table'])[...,0]
        mass=state.params[f'pair_{n}']
        np.testing.assert_allclose(gate.moments(held),mass,atol=1.e-10)
        eye=np.eye(n,dtype=bool)
        p=softmax(np.where(eye[None,None,:,:],-np.inf,held[:,:,None,:]),axis=-1)
        def cross_auc(a,b):
            a,b=a.flatten(),b.flatten()
            k=len(a)
            return (rankdata(np.r_[a,b])[:k].sum()-k*(k+1)/2)/(k*len(b))
        # Hold out a whole response table, keeping the shared anchor coordinates fixed.
        for mode in ([] if by_omit else ['same','fold_out']):
            differences=[]
            for f in range(5):
                if mode=='same':
                    ref=mass
                else:
                    training=np.delete(p,f,axis=0)
                    ref=[]
                    for mask in [~eye,eye]:
                        v=training[:,mask].reshape(-1,n)
                        ref.append((v.T@v)/len(v))
                values=parts(p[f],ref)
                pos=values[~eye].reshape(n,n-1,len(terms))
                neg=values[eye]
                differences.append((pos,np.broadcast_to(neg[:,None,:],pos.shape)))
            a,b=[np.stack(v) for v in zip(*differences)]
            for j,term in enumerate(terms):
                x,z=a[...,j],b[...,j]
                if matched:
                    out.writerow([n,mode,term,x.mean(),z.mean(),'',.5+.5*np.sign(x-z).mean(),
                                  cross_auc(x,z[:,:,0]),'','',n*5,''])
                    continue
                out.writerow([n,'enrollment',mode,'paired',term,x.mean(),z.mean(),
                              x.mean()-z.mean(),.5+.5*np.sign(x-z).mean(),x.size,n*5])
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(ids,f['ids']) and tuple(f['arms'])==ARMS
            h=f['evidence'].reshape(len(y),4,n)[:,1]
        if matched:
            # All scenarios mask exactly one template, leaving n-1 in each real or pseudo trial.
            masks=softmax(np.where(eye[None,:,:],-np.inf,h[:,None,:]),axis=-1)
            variants=np.concatenate([parts(v,mass) for v in np.array_split(masks,24)])
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                if by_omit:
                    for drop in range(n):
                        value=variants[:,drop,3]
                        keep=known&(y!=drop)
                        self_masked=known&(y==drop)
                        a=auc(value,keep,self_masked)
                        b=auc(value,keep,fixed)
                        out.writerow([n,label,drop,keep.sum(),self_masked.sum(),fixed.sum(),
                                      a,b,a-b,value[self_masked].mean(),value[fixed].mean(),
                                      value[keep].mean(),(h[self_masked].argmax(1)==drop).mean(),
                                      (h[keep].argmax(1)==drop).mean()])
                    continue
                omit=eye[y[known]]
                values=variants[known]
                positives=values[~omit].reshape(known.sum(),n-1,len(terms))
                negatives=values[omit]
                adverse=variants[fixed]
                for j,term in enumerate(terms):
                    x,z,w=positives[...,j],negatives[:,j],adverse[...,j]
                    out.writerow([n,label,term,x.mean(),z.mean(),w.mean(),
                                  .5+.5*np.sign(x-z[:,None]).mean(),cross_auc(x,z),cross_auc(x,w),
                                  cross_auc(z,w),known.sum(),fixed.sum()])
            continue
        values=parts(softmax(h,axis=1),mass)
        pred,s=outputs['dura',n]
        np.testing.assert_allclose(s[:,7]-s[:,4],values[:,3],atol=1.e-9)
        keep=s[:,4]>=0
        for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
            known=(y<n)&idx
            fixed=(y>=26)&idx
            for group,a,b in [('all',known,fixed),('hit',known&keep&(y==pred),fixed&keep),
                              ('miss',known&keep&(y!=pred),fixed&keep)]:
                for j,term in enumerate(terms):
                    v=values[:,j]
                    out.writerow([n,label,'test',group,term,v[a].mean(),v[b].mean(),
                                  v[a].mean()-v[b].mean(),auc(v,a,b),a.sum(),b.sum()])


if __name__=='__main__':
    main(sys.argv[1],matched='--matched' in sys.argv[2:] or '--omit' in sys.argv[2:],by_omit='--omit' in sys.argv[2:])
