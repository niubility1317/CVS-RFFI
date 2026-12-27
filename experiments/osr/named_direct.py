"""Test a self-contained six-view likelihood, with an optional old-to-new change term."""
import numpy as np

from . import named_change as change,named_views as views,named_support as prior
from .named_change import DEPTH,SPACE,encode,extract,cached_replay,rules

VERSION='osr-named-direct-1'
ARMS=(*prior.ARMS[:5],'joint_pair','direct_only','direct_change')
PRIMARY='direct_change'


def likelihood(z,rule):
    if z.ndim!=3 or z.shape[1]!=12 or not np.isfinite(z).all():
        raise ValueError('Expected six views and their registration changes')
    joint,extra=rule
    x=views.pairs(z[:,:6])[1]
    current=x@joint[:12]+joint[12]
    # Only the six changes appear in the marginal increment, without the R67 baseline.
    delta=z[:,6:].transpose(0,2,1)@extra[0,12:18]+extra[0,18]
    return .5*np.stack((current,current+delta),axis=2)


def all_claims(base,z,rule):
    d=likelihood(z,rule)
    return np.concatenate(((base[:,None]+np.tanh(d[:,:,0]))[:,:,None],d),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Direct(change.Change):
    version=VERSION

    def direct(self,q):
        # No legacy score evaluation or query history. Reuse this packet's gram rows.
        cross,diag=self.kernel(q,self.bank)
        z=views.partial.responses(self.models,cross,diag)
        old=None
        if len(self.counts)>1:
            bank,models=self.previous
            old=views.partial.responses(models,cross[:,:,:len(bank)],diag)
        fields=np.concatenate((z,change.change(z,old)),axis=1)
        return likelihood(fields,rules(self.params,len(self.x)))


class Membership(change.Membership):
    version,backend=VERSION,Direct
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)

    def verify_claim(self,feature,name,*,space,arm=None):
        arm=self.claim_primary if arm is None else arm
        if arm==self.claim_arms[0]:
            return super().verify_claim(feature,name,space=space,arm=arm)
        if space!=self.space or feature.shape!=(self.depth,320):
            raise ValueError('Wrong claim feature space')
        pos=self.names.index(name)
        j=self.claim_arms[1:].index(arm)
        margin=float(self.gate.direct(feature[None])[0,pos,j])
        return dict(accepted=margin>=0,margin=margin,arm=arm,candidate=name,
                    output=name if margin>=0 else None,space=self.space,version=self.version)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
