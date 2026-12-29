"""Chronological review of a contested incumbent, re-evaluating only this packet."""
import numpy as np

from .scalr_renew import infer
from .scalr_spectral_domain import SpectralDomain
from .scalr_subband import normalize


def review_cases(s,local,white,neural,cut):
    n=s.shape[1]
    idx=np.arange(len(s))
    winner=s.argmax(1)
    old=s[:,:6].argmax(1)
    orig_gap=s[idx,winner]-s[idx,old]
    old_check=(winner>=6)&(orig_gap<.25)&(local[idx,old]>local[idx,winner])
    prior=old.copy()
    previous_gap=np.zeros(len(s))
    hist_check=np.zeros(len(s),bool)
    if cut>6:
        prior=s[:,:cut].argmax(1)
        previous_gap=s[idx,winner]-s[idx,prior]
        z=normalize(white)+normalize(neural)
        hist_check=(winner>=cut)&(prior>=6)&(previous_gap<.75)&(z[idx,prior]>z[idx,winner])
    elif cut not in (0,6) or (n==6)!=(cut==0):
        raise ValueError('Wrong arrival history')
    return old,prior,old_check,hist_check,previous_gap


def restore(s,cases,earliest,previous,*,width=.5,enable_old=True,unverified=False):
    old,history,initial,eligible,gap=cases
    older=enable_old & initial
    later=eligible&(gap<width)
    if not unverified:
        older=older&(old==earliest)
        later=later&(history==previous)
    # Review the immediately preceding prefix first. Never reverse an old win.
    older=older&~later
    out=s.copy()
    out[np.flatnonzero(older),old[older]]+=.25
    out[np.flatnonzero(later),history[later]]+=width
    return out


def earlier_scores(bank,x,length,mask):
    chain=bank.methods[:length]
    models=zip(bank.waves[:length],bank.policies[:length],bank.corrections[:length],strict=True)
    states=tuple(zip(models,bank.frontiers[:length],strict=True))
    view={k:v[mask] for k,v in x.items()}
    return infer(chain,states,view,only='neighbor',primary='neighbor')[0]['neighbor']


def decisions(pair,a,b,length,use,use_direct,*,prefixes=None):
    active=use|use_direct
    paired,direct=[np.full(len(use),-1,int) for _ in range(2)]
    if active.any():
        pos=0 if length==1 else -2
        r=earlier_scores(pair.raw,a,length,active) if prefixes is None else prefixes[0][pos][active]
        direct[active]=r.argmax(1)
        if use.any():
            p=earlier_scores(pair.restored,b,length,use) if prefixes is None else prefixes[1][pos][use]
            paired[use]=(normalize(r[use[active]])+normalize(p)).argmax(1)
    return paired,direct


class PrefixEvidence(SpectralDomain):
    primary,direct_key,policy='prefix_evidence','pe_direct','prefix114'

    def evaluate(self,a,b,full,native,*,prefixes=None):
        scores,aux=super().evaluate(a,b,full,native,controls=prefixes is None)
        return self._review(a,b,scores,aux,prefixes)

    def _review(self,a,b,scores,aux,prefixes):
        cut=self.previous.cut
        paired,direct=scores['spectral_domain'],scores['sd_direct']
        x,y=[review_cases(z,aux['subband_peak'],aux['whitened_z'],aux[key],cut)
             for z,key in ((paired,'paired_z'),(direct,'direct_z'))]
        first,d0=decisions(self.previous.pair,a,b,1,x[2],y[2],prefixes=prefixes)
        old,d1=decisions(self.previous.pair,a,b,-1,x[3],y[3]&(y[4]<.5),prefixes=prefixes)
        scores.update(prefix_evidence=restore(paired,x,first,old),
                      pe_direct=restore(direct,y,d0,d1),
                      pe_initial=restore(paired,x,first,old,width=0.),
                      pe_history=restore(paired,x,first,old,enable_old=False),
                      pe_no_prior=restore(paired,x,first,old,unverified=True),
                      pe_narrow=restore(paired,x,first,old,width=.25),
                      pe_wide=restore(paired,x,first,old,width=.75))
        aux.update(spectral_scores=paired,initial_vote=first,prior_vote=old)
        return scores,aux
