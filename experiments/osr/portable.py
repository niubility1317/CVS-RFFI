"""Classifier-free open-set membership. Inputs are frozen frontend features and enrollment only."""
from pathlib import Path

import numpy as np
from scipy.special import expit,softmax

from .expansion import mixture
from .transition import Transition,ARMS,PRIMARY,VERSION

SPACE = 'pamf-f0-2701-orbit-cca-r69-paired-v1'


class Membership:
    """The decision is final before any identity proposal exists."""
    space,version,depth,arms,primary,backend = SPACE,VERSION,43,ARMS,PRIMARY,Transition

    def identity_scores(self,h,arm):
        return h

    def __init__(self,names,ids,gate):
        self.names,self.ids,self.gate = tuple(names),tuple(ids),gate
        if (len(names)!=len(gate.x) or len(set(names))!=len(names) or len(ids)!=5*len(names)
                or len(set(ids))!=len(ids)):
            raise ValueError('Invalid enrollment, duplicate device or repeated physical record')

    @classmethod
    def register(cls,names,ids,features,previous=None,params=None,*,space):
        if space!=cls.space or len(names)!=len(features) or len(ids)!=5*len(names):
            raise ValueError('Wrong paired feature space or enrollment size')
        prior = None
        if previous is not None:
            if previous.space!=cls.space:
                raise ValueError('Cannot mix feature spaces')
            names,ids = previous.names+tuple(names),previous.ids+tuple(ids)
            prior = previous.gate
        return cls(names,ids,cls.backend.register(features,prior,params))

    def scores(self,features,*,space):
        if space!=self.space or features.ndim!=3 or features.shape[1:]!=(self.depth,320):
            raise ValueError('Incompatible feature space')
        return self.gate.scores(features)

    def verify_one(self,feature,*,space,arm=None):
        arm = self.primary if arm is None else arm
        s,h = self.scores(feature[None],space=space)
        margin = float(s[0,self.arms.index(arm)])
        return dict(accepted=margin>=0,margin=margin,arm=arm,version=self.version,space=self.space,
                    identities=self.names,evidence=self.identity_scores(h[0],arm).tolist())

    @staticmethod
    def attach(decision,identity):
        """Optional presentation layer. The caller supplies a device name, never a logit column."""
        i = decision['identities'].index(identity)
        h = np.asarray(decision['evidence'])
        p = float(expit(mixture(h[None])[0]))
        hit = p*float(softmax(h)[i])
        return dict(decision,candidate=identity,output=identity if decision['accepted'] else None,
                    proxy=dict(correct=hit,wrong=p-hit,unknown=1-p))

    def save(self,path):
        g = self.gate
        with Path(path).open('xb') as f:
            np.savez(f,version=self.version,space=self.space,names=self.names,ids=self.ids,
                     support=g.x,counts=g.counts,cuts=g.cuts,audit=g.audit,**g.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['space'])!=cls.space:
                raise ValueError('Wrong paired frontend version')
            return cls(f['names'].tolist(),f['ids'].tolist(),cls.backend.load(path))
