"""Spherical predictive evidence with device exclusion before population estimation."""
from functools import cached_property

import numpy as np
from scipy.special import logsumexp

from . import cohort_agreement as old, witness_persistence
from .cohort_agreement import SPACE, DEPTH, encode, extract
from .cycle_pair import cached_prefix
from .registration_wccn import VIEWS
from experiments.pamf_phase2_practical.io import read

VERSION='osr-device-predictive-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'tail_match','predictive_raw','predictive_mask','predictive_held')
PRIMARY='predictive_held'
INDICES=np.array([i for i,d in VIEWS])
D=np.array([d for i,d in VIEWS],dtype=float)


def resolve(cfg):
    version=cfg.get('predictive_model','spherical')
    if 'aligned_run' in cfg:
        from .aligned_predict import check_config
        from . import aligned_plane
        check_config(cfg)
        return aligned_plane
    if version=='spherical':
        from . import device_predictive as module
    elif version=='named_contamination':
        from . import named_contamination as module
    elif version=='named_spread':
        from . import named_spread as module
    elif version=='named_ground':
        from . import named_ground as module
    elif version=='named_sensitivity':
        from . import named_sensitivity as module
    elif version=='named_vote':
        from . import named_vote as module
    elif version=='named_projected':
        from . import named_projected as module
    elif version=='named_plane':
        from . import named_plane as module
    elif version=='named_radius':
        from . import named_radius as module
    elif version=='named_taper':
        from . import named_taper as module
    elif version=='named_boundary':
        from . import named_boundary as module
    elif version=='named_nuisance':
        from . import named_nuisance as module
    elif version=='named_quality':
        from . import named_quality as module
    elif version=='named_repeat':
        from . import named_repeat as module
    elif version=='named_shuffle':
        from . import named_shuffle as module
    elif version=='named_library':
        from . import named_library as module
    elif version=='named_neighbor':
        from . import named_neighbor as module
    elif version=='named_veto':
        from . import named_veto as module
    elif version=='named_history':
        from . import named_history as module
    elif version=='named_smooth':
        from . import named_smooth as module
    elif version=='named_hull':
        from . import named_hull as module
    elif version=='named_dc_split':
        from . import named_dc_split as module
    elif version=='named_dc':
        from . import named_dc as module
    elif version=='named_moments':
        from . import named_moments as module
    elif version=='named_nested':
        from . import named_nested as module
    elif version=='named_pool':
        from . import named_pool as module
    elif version=='named_direct':
        from . import named_direct as module
    elif version=='named_link':
        from . import named_link as module
    elif version=='named_age':
        from . import named_age as module
    elif version=='named_change':
        from . import named_change as module
    elif version=='named_views':
        from . import named_views as module
    elif version=='named_scatter':
        from . import named_scatter as module
    elif version=='named_overlap':
        from . import named_overlap as module
    elif version=='named_cost':
        from . import named_cost as module
    elif version=='named_mixture':
        from . import named_mixture as module
    elif version=='named_proxy':
        from . import named_proxy as module
    elif version=='named_tail':
        from . import named_tail as module
    elif version=='named_support':
        from . import named_support as module
    elif version=='support_alignment':
        from . import support_alignment as module
    elif version=='six_response':
        from . import six_response as module
    elif version=='phase_anchor':
        from . import phase_anchor as module
    elif version=='local_activation':
        from . import local_activation as module
    elif version=='candidate_strength':
        from . import candidate_strength as module
    elif version=='angular_signature':
        from . import angular_signature as module
    elif version=='angular_offset':
        from . import angular_offset as module
    elif version=='angular_depth':
        from . import angular_depth as module
    elif version=='temporal_gram':
        from . import temporal_gram as module
    elif version=='profile_gap':
        from . import profile_gap as module
    elif version=='field_projector':
        from . import field_projector as module
    elif version=='template_density':
        from . import template_density as module
    elif version=='partial_identity':
        from . import partial_identity as module
    elif version=='role_mixture':
        from . import role_mixture as module
    elif version=='growth_sign':
        from . import growth_sign as module
    elif version=='band_growth':
        from . import band_growth as module
    elif version=='band_span':
        from . import band_span as module
    elif version=='moderated':
        from . import moderated as module
    else:
        raise ValueError('Unexpected predictive model')
    return module


def blocks(x):
    # Both front-end paths already zero-pad the feature blocks.
    return x[...,INDICES,:].astype(float)


class Gallery:
    """Each view has one within- and one between-device variance (trace units)."""
    def __init__(self,x):
        n,k=x.shape[:2]
        if n<2 or k<2 or x.shape[2:]!=(len(D),320):
            raise ValueError('Invalid predictive enrollment shape')
        centers=x.mean(1)
        self.origin=centers.mean(0)
        self.centers=centers-self.origin
        residual=x-centers[:,None]
        w=np.einsum('nkvj,nkvj->v',residual,residual)/(n*(k-1))
        observed=np.einsum('nvj,nvj->v',self.centers,self.centers)/(n-1)
        b=np.maximum(observed-w/k,0.)
        self.within=np.maximum(w,1.e-12)
        self.between=b
        shrink=k*b/(self.within+k*b)
        self.mean=shrink[:,None]*self.centers
        self.var=self.within*(1.+b/(self.within+k*b))
        self.background=self.within+b

    def ratios(self,q):
        z=q-self.origin
        length=np.einsum('qvj,qvj->qv',z,z)[:,None,:]
        dot=np.einsum('qvj,nvj->qnv',z,self.mean,optimize=True)
        norm=np.einsum('nvj,nvj->nv',self.mean,self.mean)
        err=np.maximum(length+norm-2*dot,0.)
        return .5*(np.log(self.background/self.var)+length/self.background-err/self.var)

    def __call__(self,q):
        return marginal(self.ratios(q))


def marginal(values):
    # Equal prior on visible identities. Divide the log ratio by true view width.
    return (logsumexp(values*D,axis=1)-np.log(values.shape[1]))/D


def episodes(x):
    """Same probes, same four-shot gallery. Only the timing of deletion differs."""
    n=len(x)
    if x.shape[:2]!=(n,5) or n<4 or not np.isfinite(x).all():
        raise ValueError('Need five finite support observations per identity')
    for f in range(5):
        bank=np.delete(x,f,axis=1)
        q=x[:,f]
        pooled=Gallery(bank).ratios(q)
        for i in range(n):
            keep=np.arange(n)!=i
            masked=marginal(pooled[:,keep])
            held=Gallery(bank[keep])(q)
            yield i,f,np.stack((masked,held))


def calibration(x):
    positives,negatives=[],[]
    for i,_,scores in episodes(x):
        positives.append(scores[:,np.arange(len(x))!=i])
        negatives.append(scores[:,i:i+1])
    a,b=(np.concatenate(rows,axis=1) for rows in (positives,negatives))
    center=(a.mean(1)+b.mean(1))/2.
    pooled=(a.var(1)+b.var(1))/2.
    slope=np.divide(a.mean(1)-b.mean(1),pooled,out=np.zeros_like(center),where=pooled>1.e-12)
    return np.stack((center,slope),axis=1)


def increments(z,rule):
    if z.ndim!=2 or z.shape[1]!=len(D) or not np.isfinite(z).all():
        raise ValueError('Invalid predictive response')
    calibrated=np.tanh(.5*(z[:,None,:]-rule[:,0])*rule[:,1]).mean(2)
    return np.column_stack((z.mean(1),calibrated))


class Predictive(old.Agreement):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        state.params[f'cal_{n}']=calibration(blocks(state.x))
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                cal=data[f'cal_{n}']
                if cal.shape!=(2,2,len(D)) or not np.isfinite(cal).all():
                    raise ValueError('Invalid predictive calibration')
                state.params[f'cal_{n}']=cal
        return state

    @cached_property
    def gallery(self):
        return Gallery(blocks(self.x))

    def combine(self,previous,z):
        tail=previous[:,7:8]
        shifts=increments(z,self.params[f'cal_{len(self.x)}'])
        return np.column_stack((previous[:,:4],tail,tail+shifts))

    def trace(self,q):
        prior,h,w=super().trace(q)
        return self.combine(prior,self.gallery(blocks(q))),h,w


def cached_replay(root,cfg,state,ids):
    parent=root.parent/cfg['mirror_ref']
    meta=read(parent/'osr/complete.json')
    if (meta['module']!='pamf-f0-2701-r69-stf-mirror-v1' or meta['parent']!=cfg['parent']
            or meta['model_seed']!=cfg['seed'] or meta['truth_read'] or meta['query_fit']):
        raise ValueError('Unusable blind prefix')
    q=cached_prefix(parent/'prediction-input','query',ids)
    prior,h,w=witness_persistence.cached_replay(root,cfg,state,ids)
    z=np.concatenate([state.gate.gallery(blocks(q[i:i+128])) for i in range(0,len(q),128)])
    return state.gate.combine(prior,z),h,w,z


class Membership(old.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Predictive

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
