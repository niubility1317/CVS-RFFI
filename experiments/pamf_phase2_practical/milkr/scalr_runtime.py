"""One pass per packet for the unchanged R114/R117 classifiers and OSR handoff.

A Prepared object stores only the immutable registration. Query-dependent values
are local to a single call. The two PAMF paths share the same physical waveform.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from . import scalr_incremental as ridge, scalr_local as loc, scalr_renew as renew
from . import scalr_gain as gain, scalr_persistence as persistence, scalr_resample as resample
from . import scalr_wave as wave, scalr_subband as band, scalr_neighbor as near
from .scalr_paired_metric import views, labels
from .scalr_pool_steer import add_evidence
from .scalr_prefix_evidence import PrefixEvidence
from .scalr_stacking import apply
from .scalr_trust import combine


def parallel(core, f, normalized, initial, compiled=None):
    """The R13 parallel decision does not depend on its history diagnostics."""
    table = (core.head.evaluate(f, normalized=normalized) if compiled is None else
             compiled.scores(core.head.reference,normalized,f))
    if core.anchor is None:
        return {'B_R':table['reference']}
    r, w = table['reference'],table['whiten']
    source = core.source
    e = source.experts[0]
    cross, _, d = ridge._pair(normalized, source.views, e.spec, e.tau)
    def nearest(z):
        return np.partition(z[:,core.neighbors.index],1,axis=2)[:,:,:2].mean(2)
    dist = nearest(d),nearest(d/core.neighbors.radius)
    l,h,gaps,z = gain._decision_scores(core.rule,core.scale,core.steps,r,w,initial,dist)
    geom = gain._geometry(core.geometry,cross,l,h)
    left,right,_,flip = persistence._rerank(core,l,h,geom)
    prob = core.models[2].probabilities(gain.design(l,h,gaps,z,geom,w,flip))
    gap = np.where(gain._credible(prob),gaps['r11'],gaps['stage_veto'])
    return {'parallel':persistence.d._compose(left,right,gap)}


def physical(bank, x, iq):
    """Compute physical-only terms once for all prefixes of both paths."""
    g = band.gram(x,bank.waves[-1].support)
    w = wave.kernels(x,bank.waves[-1].support)
    out = []
    for i,(h,op,support) in enumerate(zip(bank.methods,bank.frontiers,bank.waves,strict=True)):
        cross = g[:,:,:len(h.y)]
        local = op.evidence(cross)[0]
        joint = support.evaluate(iq)[2]
        phase,term = op.mappings[0].scores(x,cross[0])
        if not i:
            out.append((local,joint,phase,term))
            continue
        v,_,pooled = renew.ex.auxiliary(op.changes[0],x,cross[0])
        old,_,anchor = renew.ex.auxiliary(op.changes[1],x,cross[0])
        extra = op.spectral.evaluate(iq)[0].mean(0)
        out.append((local,joint,phase,term,extra,w[:,:,:len(h.y)].mean(0),cross,
                    .5*(v+old),pooled,anchor))
    return out


def classify(bank, x, f, features, support_features, shared, cached=None, raw_prefixes=None):
    """Return all earlier R88 prefix scores of this observation as well as the last."""
    chain = bank.methods
    clean = {k:v for k,v in f.items() if k!='observed_iq'}
    blocks = loc.blocks(clean)
    source = chain[0].anchor.core.source
    normalized = ridge._views(clean,[e.spec for h in chain for e in h.anchor.core.source.experts])
    initial = ridge._outputs(normalized,source.views,source.experts,source.gate,source.count)[0] @ source.weights
    result = []
    for i,(h,op) in enumerate(zip(chain,bank.frontiers,strict=True)):
        base = parallel(h.anchor.core,clean,normalized,initial,None if cached is None else cached[1][i])
        scores,_,raw = loc.point(h,clean,blocks,anchor_scores=base)
        now = scores['local_joint']
        local,joint,phase,term = shared[i][:4]
        fused = joint+.5*raw
        if not i:
            updated = 2.5*now+fused+.5*local
            first = updated+phase.mean(0)+term
            prior = updated.argmax(1)
            result.append(first)
        else:
            cut = len(chain[i-1].names)
            g = loc.affinity(blocks,h.banks['joint'].vectors)
            samples = bank.policies[i].evaluate(blocks,h) if cached is None else cached[0][i].score(g,h)
            estimate,z = resample.adjust(now,previous,raw,samples)
            pressure = bank.corrections[i]
            confidence = np.where(pressure.hard*z>=0,1.,1-z*z)
            voted = estimate['resample'].copy()
            voted[:,:cut] += (.5*(pressure.hard+pressure.soft)*confidence)[:,None]
            extra,kernel,cross,shift,pooled,anchor = shared[i][4:10]
            updated = .25*wave.fuse(voted,joint,True)+.75*fused+.5*extra+1.5*local
            context = g.mean(0)+kernel+cross.mean(0)
            coordinates = .25*(context+shift)
            space = op.spaces[0]
            dist = space.distances(coordinates)
            latent = loc.affinity(features,support_features[:len(h.y)])
            similarities = np.tensordot(op.native_weights,latent,axes=1)
            native = op.spaces[2].distances(similarities)[-1]
            response = coordinates@space.projection@space.ridge,renew.simplex(space,coordinates,dist[1])
            current = updated+phase.mean(0)+term
            chosen = renew.advance(result[-1],first,prior,updated,raw,phase,term,f['teacher_probs'],
                                   pooled,anchor,dist,native,'align',response=response)
            if cached is None:
                conditioned = near.conditioned(op.changes[0],x,similarities,h.y)
                candidates = (*near.match(cross[0],similarities,h.y),conditioned)
            else:
                records = cross[0],cross[0]*similarities,similarities/shared[i][10]
                candidates = tuple(v.reshape(len(x),-1,5).max(2) for v in records)
            result.append(near.update(chosen,cut,6,.5*(pooled+anchor),current,native,response[0],
                                      candidates,'neighbor'))
        if raw_prefixes is not None:
            # The canonical R88 diagnostic is the local value before the final
            # merge. The first and later stages already computed this separately.
            raw_prefixes.append((current if i else first).copy())
        previous = now
    return result


@dataclass(frozen=True)
class Prepared:
    registration: object
    projections: object = None

    @classmethod
    def prepare(cls, model, *, cached=False):
        if not isinstance(model,PrefixEvidence) or model.primary not in ('originals','prefix_evidence'):
            raise ValueError('Use a registered R114 or R117 model')
        pair = model.previous.pair
        labels(pair)
        for a,b in zip(pair.raw.methods,pair.restored.methods,strict=True):
            if a.names!=b.names or a.ids!=b.ids or not np.array_equal(a.y,b.y):
                raise ValueError('Mismatched registration prefixes')
        if cached:
            from .scalr_support_cache import Registered
            return cls(model,Registered.build(model))
        return cls(model)

    def predict_one(self, a, b, *, raw_prefixes=None):
        return self._evaluate(a,b,prefixes_only=False,raw_prefixes=raw_prefixes)

    def prefix_scores(self,a,b):
        """Stop before the final gallery, which can span multiple registered blocks."""
        if len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1:
            raise ValueError('Expected a single physical packet')
        return self.prefix_batch(a,b)

    def prefix_batch(self,a,b):
        """Independent per-packet scores with the same registered projections."""
        if self.projections is None:
            raise ValueError('Prepare fixed projections before pooling block scores')
        return self._evaluate(a,b,prefixes_only=True)

    def _evaluate(self,a,b,*,prefixes_only,raw_prefixes=None):
        if not prefixes_only and (len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1):
            raise ValueError('Expected a single physical packet')
        model = self.registration
        old = model.previous
        stack = old.previous
        trust = stack.previous
        continuity = trust.previous
        steering = continuity.previous
        transfer = steering.parent
        pair = transfer.base
        x,r,p = views(a,b)
        cache = self.projections
        if cache is None:
            common = physical(pair.raw,x,a['observed_iq'])
            d1 = d2 = None
        else:
            common = cache.physical(pair.raw,x)
            d1,d2 = cache.branches
        raw = classify(pair.raw,x,a,r,model.support[1],common,d1,raw_prefixes)
        rec = classify(pair.restored,x,b,p,model.support[2],common,d2)
        s,t = raw[-1],rec[-1]
        if cache is None:
            evidence,_ = transfer.predict(a,b,dict(raw=s,pagr=t,mean=.5*(s+t)))
            phase = steering.spaces['joint'].evidence(x)
            inputs = dict(s_raw=s,s_pagr=t,s_steer=add_evidence(evidence['transfer'],phase),
                          s_ac_direct=add_evidence(evidence['direct'],phase))
            path,detail = continuity.evaluate(x,r,p,inputs)
            direct,paired = path['native'],path['continuity']
        else:
            direct,paired,phase,detail,matched = cache.transfer(continuity,x,r,p,s,t,old.cut)
        mixed = combine(direct,paired,trust.weight)
        stacked = apply(mixed,stack.weight,s,t)
        native = apply(direct,stack.direct,s)
        prior = (raw[-2],rec[-2]) if len(raw)>1 else None
        memory,count = old.evaluate(a,b,stacked,native,paired,direct,previous_pair=prior)
        if prefixes_only:
            return raw,rec,memory,matched
        if cache is None:
            decisions,info = model.evaluate(a,b,memory['memory'],memory['mem_direct'],prefixes=(raw,rec))
        else:
            from .scalr_support_cache import matching
            evidence,local = matching(model,memory['memory'],memory['mem_direct'],matched)
            decisions,info = model._review(a,b,evidence,local,(raw,rec))
        v = decisions[model.primary][0]
        prob = softmax(v)
        ranked = np.sort(v)
        h = pair.raw.methods[-1]
        version = h.version+'/continuity101/trust102/stack103/memory104/'+model.policy
        return dict(classes=h.names,coordinate_version=version,scores=v,direct=decisions[model.direct_key][0],
                    raw=s[0],restored=t[0],distances=detail['distance'][0],phase_log_match=phase[0],
                    recovered_cosine=detail['recovered_cosine'][0],paired_weight=trust.weight,
                    paired_scores=paired[0],seed_scores=mixed[0],native_scores=direct[0],
                    early_weights=stack.weight.copy(),replayed=bool(count),parent_scores=memory['memory'][0],
                    margin=float(ranked[-1]-ranked[-2]),entropy=float(-prob@np.log(prob.clip(1.e-30))),
                    group_margin=float(v[:6].max()-v[6:].max()) if len(v)>6 else None,
                    agree=bool(s.argmax()==t.argmax()),**{k:value[0] for k,value in info.items()})
