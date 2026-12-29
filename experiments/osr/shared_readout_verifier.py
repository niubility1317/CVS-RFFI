"""Single-packet OSR with an injectable same-record readout and a named upstream proposal."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import joint_history_verifier as history,prepared_osr as fast

METHODS=("guarded","paired","split","now")
RULES=(fast.LOCKED,)+tuple("locked_history_"+k for k in METHODS)


def key(capsule,space):
    require(bool(capsule) and bool(space),"Missing input identity")
    return capsule+"|"+space


class Endpoint:
    """A snapshot of one enrollment. The classifier supplies the name; it never receives OSR truth."""
    def __init__(self,readout,base,extra,*,capsule,space):
        self.names=tuple(base.names)
        self.ids=tuple(base.ids)
        self.space=space
        self.side=key(capsule,space)
        require(callable(readout) and base.space==space and base.arm==fast.LOCKED
                and extra.space==self.side and extra.names==self.names and extra.ids==self.ids,
                "Readout or registration mismatch")
        self.readout,self.base,self.extra=readout,base,extra

    def _check(self,space):
        require(space==self.space and self.extra.space==self.side and self.extra.names==self.names
                and self.extra.ids==self.ids,"Wrong input version or stale enrollment")

    def verify(self,received,name,*,space,method="paired"):
        self._check(space)
        require(name in self.names and method in METHODS and received.shape==(2,256)
                and received.dtype==np.float32 and np.isfinite(received).all(),"Need one packet and a registered name")
        return self.verify_readout(*self.readout(received[None]),name,space=space,method=method)

    def verify_readout(self,f,h,x,name,*,space,method="paired"):
        self._check(space)
        require(len(f)==len(h)==len(x)==1 and method in METHODS and name in self.names,
                "Need a single matched readout and a registered name")
        a=self.base.verify(f[0],h[0],name,space=space)
        return self.extra.verify(x[0],name,a["margin"],space=self.side,method=method)

    def block(self,f,h,x,*,space):
        """Pre-binding audit on independent records. The order of names is self.names."""
        self._check(space)
        require(len(f)==len(h)==len(x),"Different packet counts")
        b=self.base.locked_scores(f,h,space=space)
        terms=history.scores(self.extra.model,*history.measure(x))
        columns=[history.METHODS.index(m) for m in METHODS]
        result=np.concatenate((b[:,:,None],history.combine(b[:,:,None],terms[:,:,columns])),axis=2)
        require(np.isfinite(result).all(),"Nonfinite shared decisions")
        return result


def load_pagr(folder,n,readout,*,capsule):
    """Only the adapter and the base state loader here depend on the specified recovery frontend."""
    from . import aligned_pagr as front
    ref=front.Bank.load(folder/f"base-{n}.npz",folder/f"plane-{n}.npz")
    require(n==len(ref.names),"Incorrect snapshot size")
    extra=history.Bank.load(folder/f"state-{n}.npz",ref.names,ref.ids,space=key(capsule,front.INPUT))
    return Endpoint(readout,fast.Prepared(ref,space=front.INPUT),extra,capsule=capsule,space=front.INPUT)
