"""Closed-set registration and one-record handoff for the R20 family."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .milkr import scalr_admission, scalr_cohort, scalr_local, scalr_pressure, scalr_quality, scalr_resample
from .milkr.prior_fusion import head_columns


@dataclass(frozen=True)
class Registration:
    methods: tuple
    policies: tuple
    readout: str
    corrections: tuple = ()

    @classmethod
    def start(cls, old_classes, mapped, labels, ids, *, path, version, fixed, readout):
        """Initialize B using this receiver's 30 old-class supports and its frozen source rule."""
        if path not in ('S0Q0','S1Q1') or readout not in ('local_full','cohort','resample','admission','pressure','quality'):
            raise ValueError('Unknown registration readout or input path')
        head = scalr_local.Step.register(old_classes,mapped,labels,ids,path,version,fixed,())
        first = scalr_resample.Committee.fit(head) if readout=='admission' else None
        return cls((head,),(first,),readout,(None,) if readout in ('pressure','quality') else ())

    @classmethod
    def load(cls, support_dir, *, readout, n, policy_dir=None, initial_dir=None, correction_dir=None):
        """Inputs are individual receiver directories. n counts registered new classes."""
        if readout not in ('local_full','cohort','resample','admission','pressure','quality') or n not in (0,5,10,20):
            raise ValueError('Unrecognized readout or session')
        if readout!='local_full' and n and policy_dir is None:
            raise ValueError('A matching policy directory is required')
        heads, policies, corrections = [], [], []
        if readout in ('pressure','quality') and n and correction_dir is None:
            raise ValueError('Matching pressure correction files required')
        for number in (0,5,10,20):
            h = scalr_local.Step.load(Path(support_dir)/f'local-{number}.npz',heads)
            if len(h.names)!=6+number:
                raise ValueError('State belongs to another stage')
            if not number and readout=='admission':
                if initial_dir is None:
                    raise ValueError('R24 requires an initial committee')
                policy = scalr_resample.Committee.load(Path(initial_dir)/'admission-0.npz',h)
            elif not number or readout=='local_full':
                policy = None
            elif readout=='cohort':
                policy = scalr_cohort.load(Path(policy_dir)/f'cohort-{number}.npz',h.version)
            elif readout=='quality':
                policy = scalr_quality.Weights.load(Path(policy_dir)/f'quality-{number}.npz',h)
            else:
                policy = scalr_resample.Committee.load(Path(policy_dir)/f'resample-{number}.npz',h)
            if readout in ('pressure','quality'):
                corrections.append(scalr_pressure.Pressure.load(
                    Path(correction_dir)/f'pressure-{number}.npz', h.version) if number else None)
            heads.append(h)
            policies.append(policy)
            if number==n:
                break
        return cls(tuple(heads),tuple(policies),readout,tuple(corrections))

    def append(self,new_classes,mapped,labels,ids,*,version):
        """Return a new state. Provide only new support, labels in the expanded table."""
        h = self.methods[-1]
        data = scalr_local.Step.register(h.names+tuple(new_classes),mapped,labels,ids,h.path,
                                         version,h.fixed,self.methods)
        chain = self.methods+(data,)
        if self.readout=='local_full':
            policy = None
        elif self.readout=='cohort':
            policy = scalr_cohort.Policy.fit(chain)
        elif self.readout=='quality':
            policy = scalr_quality.Weights.fit(data)
        else:
            policy = scalr_resample.Committee.fit(data)
        corrections = self.corrections
        if self.readout in ('pressure','quality'):
            corrections += (scalr_pressure.Pressure.fit(chain),)
        return Registration(chain,self.policies+(policy,),self.readout,corrections)

    def predict_one(self,mapped):
        """A mapped observation is a dict with one batch row per frozen C4/C8 feature."""
        if self.readout=='local_full':
            result = scalr_local.predict_one(self.methods,mapped)
        elif self.readout=='cohort':
            result = scalr_cohort.predict_one(self.methods,self.policies,mapped)
        elif self.readout=='quality':
            states = tuple(zip(self.policies,self.corrections,strict=True))
            result = scalr_quality.predict_one(self.methods,states,mapped)
        elif self.readout=='pressure':
            result = scalr_pressure.predict_one(self.methods,self.policies,self.corrections,mapped)
        elif self.readout=='admission':
            result = scalr_admission.predict_one(self.methods,self.policies,mapped)
        else:
            result = scalr_resample.predict_one(self.methods,self.policies,mapped)
        names = result['classes']
        scores = result['scores']
        if not np.isfinite(scores).all() or scores.shape!=(len(names),):
            raise ValueError('Invalid all-class score')
        order = sorted(range(len(names)), key=lambda i:(-scores[i], names[i]))
        result.update(readout=self.readout,winner=names[order[0]],candidate_order=tuple(order),
                      rejection_enabled=False)
        return result

    def predict_received(self,iq,*,reader,bridge,engine,source_classes):
        """One already received observation, with its matched frozen models on visible cuda:0."""
        from .scalr_shared_run import mapping
        signal = np.asarray(iq)
        if signal.shape!=(2,256) or signal.dtype!=np.float32 or not np.isfinite(signal).all():
            raise ValueError('Expected one finite float32 received record shaped (2,256)')
        if (engine is not None)!=(self.methods[-1].path=='S1Q1'):
            raise ValueError('Restoration must match the support path')
        columns = head_columns(list(source_classes),list(self.methods[0].names))
        return self.predict_one(mapping(reader,bridge,engine,columns,signal[None],1))
