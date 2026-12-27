"""R88 at one shot. No replicated observations, within-class whitening or learned view weights."""
from dataclasses import dataclass

import numpy as np

from . import scalr_renew as renew
from .scalr_budget import One

cc,near,core,band,loc = renew.cc,renew.near,renew.core,renew.band,renew.loc
wave,period = core.wave,core.parent


def geometry(g):
    """One support per label. Within-class residual projector vanishes."""
    eye = np.eye(len(g))
    ridge = np.linalg.solve(g+.1*eye,eye)*np.sqrt(2.)
    centers = g@ridge
    p = g+centers@centers.T
    sep = np.sqrt(np.maximum(np.diag(p)[:,None]+np.diag(p)-2*p,0.))
    np.fill_diagonal(sep,0.)
    return renew.ex.Geometry(eye,np.diag(g),np.zeros_like(g),eye,np.diag(g),ridge,centers,sep)


def phase_map(x,y,raw,mask):
    profile = period.Profile.fit(x[mask])
    lags,template = core.correlations(x[mask],profile)
    phase,aligned = core.transform(x,profile,lags,template)
    # Without same-ID pairs use the narrower fixed bandwidth already used in R70.
    width = .08
    kernels = core.kernels(phase,phase,raw,band.gram(aligned,aligned)[0],width)
    return core.Adaptation(profile.delays,profile.window,lags,template,phase,aligned,width,
                           *wave.fit_operators(kernels,y,()))


def aux(op,x,raw):
    phase,aligned = core.transform(x,period.Profile(op.delays,op.window),op.lags,op.template)
    g = core.kernels(phase,op.phase,raw,band.gram(aligned,op.aligned)[0],op.width)
    return g.mean(0),2*band.normalize(wave.evidence(g,op.coef,op.bias)[:,0]).mean(0)


@dataclass(frozen=True)
class OneNeighbor(One):
    features: dict
    subband: tuple
    periodic: object
    changes: tuple
    space: object
    native: object

    @classmethod
    def add(cls,f,y,ids,rule,previous):
        source = One.add(f,y,ids,rule,previous)
        x,y = source.x,source.source.source.y
        if not np.array_equal(y,np.arange(len(x))):
            raise ValueError('One real support per class required')
        features = {key:v for key,v in f.items() if key!='observed_iq'}
        if previous is not None:
            features = {a:np.concatenate((previous.features[a],b)) for a,b in features.items()}
        sub = band.gram(x,x)
        all_rows = np.ones(len(x),bool)
        periodic = period.Mapping.fit(x,sub[0],y,mask=all_rows)
        changes = tuple(phase_map(x,y,sub[0],m) for m in (all_rows,y<features['teacher_probs'].shape[1]))
        aligned = [renew.ex.auxiliary(op,x,sub[0],training=True) for op in changes]
        common = cc.context_kernel(features,features,x,x,sub)
        z = renew.prism.pamf(features)
        return cls(source.source,x,source.coef,features,wave.fit_operators(sub[:2],y,()),periodic,
                   changes,geometry(.25*(common+np.mean(aligned,0))),geometry(loc.affinity(z,z).mean(0)))

    def step(self,f,x,prev,base,prior):
        y = self.source.source.y
        sub = band.gram(x,self.x)
        local = band.normalize(wave.evidence(sub[:2],*self.subband)[:,0]).mean(0)
        updated = self.scores(f,None)+(.5 if prev is None else 1.5)*local
        op = self.periodic
        g = period.kernels(op.profile.transform(x),op.basis,sub[0])
        v = band.normalize(wave.evidence(g,op.coef,op.offset)[:,0])
        phase,joint = v[:2],v[2:].mean(0)
        current = updated+phase.mean(0)+joint
        if prev is None:
            return current,current,updated.argmax(1)
        (a,pooled),(b,anchor) = (aux(t,x,sub[0]) for t in self.changes)
        cross = .25*(cc.context_kernel(f,self.features,x,self.x,sub)+.5*(a+b))
        dist = self.space.distances(cross)
        z = cross@self.space.ridge
        latent = loc.affinity(renew.prism.pamf(f),renew.prism.pamf(self.features)).mean(0)
        native = self.native.distances(latent)[-1]
        out = renew.advance(prev,base,prior,updated,local,phase,joint,f['teacher_probs'],
                            pooled,anchor,dist,native,'align',response=(z,renew.simplex(self.space,cross,dist[1])))
        neighbors = (*near.match(sub[0],latent,y),near.conditioned(self.changes[0],x,latent,y))
        near.update(out,prev.shape[1],base.shape[1],.5*(pooled+anchor),current,native,z,neighbors,'neighbor')
        return out,base,prior
