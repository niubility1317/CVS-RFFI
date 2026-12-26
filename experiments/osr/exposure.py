"""Comparison of equally funded gallery classifiers, trained with and without source OE."""
import numpy as np

from .expansion import mixture,features,advance,innovation
from .transfer import relations,Transfer
from .verifier import unit

VERSION = 'osr-exposure-1'
ARMS = ('control','exposed','control_zero','exposed_zero',
        'control_guard','exposed_guard','symmetric','adaptive')
PRIMARY = 'exposed_guard'


def evaluate(x,params):
    z = (x-params['mu'])/params['sd']
    out = []
    for tag in ['control','exposed']:
        h = z
        for layer in (0,2,4):
            h = h@params[f'{tag}_w{layer}'].T+params[f'{tag}_b{layer}']
            if layer<4:
                h = np.maximum(h,0.)
        out.append(h[...,0])
    return np.stack(out,axis=0)


class Exposure(Transfer):
    @classmethod
    def register(cls,batch,previous=None,params=None):
        fresh = unit(batch)
        if fresh.ndim!=4 or fresh.shape[1:]!=(5,21,320):
            raise ValueError('Expected 5-shot multiview enrollment')
        if previous is None:
            if params is None:
                raise ValueError('Source weights missing')
            x,counts,cuts = fresh,[],[]
        else:
            if params is not None:
                raise ValueError('Cannot change source model at registration')
            x = np.concatenate([previous.x,fresh])
            counts,cuts,params = previous.counts,previous.cuts.tolist(),previous.params
        both = np.concatenate([evaluate(relations(x[:,i],np.delete(x,i,axis=1)),params)
                               for i in range(5)],axis=1)
        threshold = []
        for logits in both:
            d = 0.
            if counts:
                cut = counts[-1]
                old = logits[np.tile(np.arange(len(x))<cut,5)]
                d = np.quantile(innovation(old,cut)[0],.98,method='higher')
            threshold.append([np.quantile(mixture(logits),.05),d])
        return cls(x,counts+[len(x)],np.asarray(cuts+[threshold]),params)

    def scores(self,q):
        logits = evaluate(relations(unit(q),self.x),self.params)
        evidence,guards = [],[]
        for j,model in enumerate(logits):
            for i,n in enumerate(self.counts):
                llr = mixture(model[:,:n])
                margin = llr-self.cuts[i,j,0]
                if not i:
                    guard = margin
                else:
                    change,win = innovation(model[:,:n],self.counts[i-1])
                    guard = advance(guard,margin,win,change-self.cuts[i,j,1],'conditional')
            evidence.append(llr)
            guards.append(guard)
        first,second = evidence
        a,b = first-self.cuts[-1,0,0],second-self.cuts[-1,1,0]
        return np.column_stack((a,b,first,second,*guards,(a+b)/2,np.maximum(guards[1],np.minimum(a,b)))),np.column_stack(logits)

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unregistered candidate')
        s,h = self.scores(feature[None])
        value = float(s[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=value>=0,margin=value,evidence=h[0].tolist(),version=VERSION)

    def save(self,path):
        from pathlib import Path
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,cuts=self.cuts,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Invalid OE state')
            params = {k:f[k] for k in f.files if k not in {'version','support','counts','cuts'}}
            return cls(f['support'],f['counts'].tolist(),f['cuts'],params)
