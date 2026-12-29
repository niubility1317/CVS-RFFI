"""Apply same-record evidence to original names without letting a new name replace one."""
import numpy as np
from .scalr_prefix_evidence import PrefixEvidence
from .scalr_subband import normalize


def refine_originals(scores,local,match,*,inside=True,require_both=True,width=.125):
    if scores.shape!=local.shape or match.shape!=scores.shape or scores.shape[1]<6:
        raise ValueError('Inconsistent enrolled columns')
    out=scores.copy()
    o=scores[:,:6]
    peak=o.max(1)
    candidate=match[:,:6].argmax(1)
    active=candidate!=o.argmax(1)
    if require_both:
        active &= candidate==local[:,:6].argmax(1)
    tie=np.zeros(len(o),bool)
    if out.shape[1]>6:
        tie=peak==scores[:,6:].max(1)
    if inside:
        z=normalize(o)+.25*normalize(match[:,:6])
        updated=z-z.max(1,keepdims=True)+peak[:,None]
        use=active&~tie
        out[use,:6]=updated[use]
    if out.shape[1]>6 and width>0:
        # The joint score must confirm the top original across the complete roster.
        name=out[:,:6].argmax(1)
        gap=scores[:,6:].max(1)-peak
        recover=(gap>0)&(gap<width)&(match.argmax(1)==name)
        out[np.flatnonzero(recover),name[recover]]+=width
    return out


def variants(full,direct,local,paired,native):
    return dict(originals=refine_originals(full,local,paired),
                orig_direct=refine_originals(direct,local,native),
                orig_inside=refine_originals(full,local,paired,width=0.),
                orig_only=refine_originals(full,local,paired,inside=False),
                orig_wide=refine_originals(full,local,paired,width=.25),
                orig_single=refine_originals(full,local,paired,require_both=False),
                orig_band=refine_originals(full,local,local))


class Originals(PrefixEvidence):
    primary,direct_key,policy='originals','orig_direct','originals117'

    def evaluate(self,a,b,full,native,*,prefixes=None):
        scores,aux=super().evaluate(a,b,full,native,prefixes=prefixes)
        s,v=scores['prefix_evidence'],scores['pe_direct']
        if prefixes is None:
            scores.update(variants(s,v,aux['subband_peak'],aux['paired_match'],aux['direct_match']))
        else:
            scores.update(originals=refine_originals(s,aux['subband_peak'],aux['paired_match']),
                          orig_direct=refine_originals(v,aux['subband_peak'],aux['direct_match']))
        aux.update(prefix_scores=s,prefix_direct=v)
        return scores,aux
