"""Closed-set registration and one-record handoff for the R20 family."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .milkr import scalr_admission, scalr_cohort, scalr_frontier, scalr_local, scalr_modulate, scalr_prefix, scalr_pressure, scalr_quantile, scalr_quality, scalr_resample, scalr_relative, scalr_wave, scalr_survival, scalr_spectral, scalr_guard, scalr_subband, scalr_witness, scalr_cycle, scalr_coherent, scalr_endorse, scalr_periodic, scalr_revision, scalr_quorum, scalr_rephase, scalr_exchange, scalr_concord, scalr_prism, scalr_renew
from .milkr.prior_fusion import head_columns

BUDGETS = {'revisit':scalr_renew.Bank,'neighbor':scalr_renew.Bank,'align':scalr_renew.Bank,'contrast':scalr_renew.Bank,'reconcile':scalr_renew.Bank,'accord':scalr_renew.Bank,'renew':scalr_renew.Bank,'prism':scalr_prism.Bank,'concord':scalr_concord.Bank,'exchange':scalr_exchange.Bank,'rephase':scalr_rephase.Bank,'quorum':scalr_periodic.Bank,'revision':scalr_periodic.Bank,'periodic':scalr_periodic.Bank,'endorse':scalr_coherent.Bank,'coherent':scalr_coherent.Bank,'cycle':scalr_cycle.Bank,'witness':scalr_witness.Bank,'subband':scalr_subband.Bank,'guard':scalr_spectral.Spectral,'spectral':scalr_spectral.Spectral,'frontier':scalr_frontier.Frontier, 'quantile':scalr_quantile.Budget,
           'survival':scalr_survival.Budget}
RAW = ('prefix','relative','modulate',*(k for k in BUDGETS if k!='neighbor'))
WAVE = ('wave','neighbor',*RAW)
PRESSURE = ('pressure','quality',*WAVE)
READOUTS = ('local_full','cohort','resample','admission',*PRESSURE)


@dataclass(frozen=True)
class Registration:
    methods: tuple
    policies: tuple
    readout: str
    corrections: tuple = ()
    waves: tuple = ()
    frontiers: tuple = ()
    correct_old: bool = True

    @classmethod
    def start(cls, old_classes, mapped, labels, ids, *, path, version, fixed, readout):
        """Initialize B using this receiver's 30 old-class supports and its frozen source rule."""
        if readout in RAW and path!='S0Q0':
            raise ValueError('The readout requires raw received records')
        allowed = scalr_local.NEIGHBOR_PATHS if readout=='neighbor' else ('S0Q0','S1Q1')
        if path not in allowed or readout not in READOUTS:
            raise ValueError('Unknown registration readout or input path')
        if readout in WAVE:
            mapped = dict(mapped)
            iq = mapped.pop('observed_iq')
        head = scalr_local.Step.register(old_classes,mapped,labels,ids,path,version,fixed,())
        first = scalr_resample.Committee.fit(head) if readout=='admission' else None
        waves = (scalr_wave.Wave.append(head,iq,None),) if readout in WAVE else ()
        frontiers = (None,) if readout in BUDGETS else ()
        if readout in ('subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
            frontiers = (BUDGETS[readout].fit(head,waves[0]),)
        return cls((head,),(first,),readout,(None,) if readout in PRESSURE else (),waves,frontiers)

    @classmethod
    def load(cls, support_dir, *, readout, n, policy_dir=None, initial_dir=None, correction_dir=None, wave_dir=None,
             frontier_dir=None, budget_dir=None):
        """Inputs are individual receiver directories. n counts registered new classes."""
        if readout not in READOUTS or n not in (0,5,10,20):
            raise ValueError('Unrecognized readout or session')
        if readout!='local_full' and n and policy_dir is None:
            raise ValueError('A matching policy directory is required')
        heads, policies, corrections, waves, frontiers = [], [], [], [], []
        decisions = frontier_dir if readout=='frontier' else budget_dir
        if readout in BUDGETS and (n or readout in ('subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit')) and decisions is None:
            raise ValueError('Matching budget policy directory required')
        if readout in WAVE and wave_dir is None:
            raise ValueError('Waveform state directory required')
        if readout in PRESSURE and n and correction_dir is None:
            raise ValueError('Matching pressure correction files required')
        for number in (0,5,10,20):
            h = scalr_local.Step.load(Path(support_dir)/f'local-{number}.npz',heads)
            if h.path in scalr_local.PAGR_PATHS and readout!='neighbor':
                raise ValueError('PAGR state requires the R88 readout')
            if readout in RAW and h.path!='S0Q0':
                raise ValueError('The readout requires raw received records')
            if readout in BUDGETS:
                frontiers.append(BUDGETS[readout].load(
                    Path(decisions)/f"{'spectral' if readout=='guard' else readout}-{number}.npz",h) if number or readout in ('subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') else None)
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
            if readout in PRESSURE:
                corrections.append(scalr_pressure.Pressure.load(
                    Path(correction_dir)/f'pressure-{number}.npz', h.version) if number else None)
            if readout in WAVE:
                waves.append(scalr_wave.Wave.load(Path(wave_dir)/f'wave-{number}.npz',h))
            heads.append(h)
            policies.append(policy)
            if number==n:
                break
        return cls(tuple(heads),tuple(policies),readout,tuple(corrections),tuple(waves),tuple(frontiers))

    def append(self,new_classes,mapped,labels,ids,*,version):
        """Return a new state. Provide only new support, labels in the expanded table."""
        h = self.methods[-1]
        if self.readout in WAVE:
            mapped = dict(mapped)
            iq = mapped.pop('observed_iq')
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
        if self.readout in PRESSURE:
            corrections += (scalr_pressure.Pressure.fit(chain),)
        waves = self.waves
        if self.readout in WAVE:
            waves += (scalr_wave.Wave.append(data,iq,waves[-1]),)
        frontiers = self.frontiers
        if self.readout in BUDGETS:
            frontiers += (BUDGETS[self.readout].fit(data if self.readout in ('spectral','guard','subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') else chain,waves[-1]),)
        return Registration(chain,self.policies+(policy,),self.readout,corrections,waves,frontiers,self.correct_old)

    def predict_one(self,mapped):
        """A mapped observation is a dict with one batch row per frozen C4/C8 feature."""
        if self.readout=='local_full':
            result = scalr_local.predict_one(self.methods,mapped)
        elif self.readout=='cohort':
            result = scalr_cohort.predict_one(self.methods,self.policies,mapped)
        elif self.readout=='quality':
            states = tuple(zip(self.policies,self.corrections,strict=True))
            result = scalr_quality.predict_one(self.methods,states,mapped)
        elif self.readout in WAVE:
            states = tuple(zip(self.waves,self.policies,self.corrections,strict=True))
            if self.readout in ('exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                model = {'revisit':scalr_renew,'neighbor':scalr_renew,'align':scalr_renew,'contrast':scalr_renew,'reconcile':scalr_renew,'accord':scalr_renew,'renew':scalr_renew,'prism':scalr_prism,'concord':scalr_concord,'exchange':scalr_exchange}[self.readout]
                result = model.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),
                                           mapped,correct_old=self.correct_old,
                                           **({'primary':self.readout} if model is scalr_renew else {}))
            elif self.readout=='rephase':
                result = scalr_rephase.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),
                                                   mapped,correct_old=self.correct_old)
            elif self.readout=='quorum':
                result = scalr_quorum.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='revision':
                result = scalr_revision.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='periodic':
                result = scalr_periodic.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='endorse':
                result = scalr_endorse.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='coherent':
                result = scalr_coherent.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='cycle':
                result = scalr_cycle.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='witness':
                result = scalr_witness.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='subband':
                result = scalr_subband.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='guard':
                result = scalr_guard.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='spectral':
                result = scalr_spectral.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='modulate':
                result = scalr_modulate.predict_one(self.methods,states,mapped)
            elif self.readout=='relative':
                result = scalr_relative.predict_one(self.methods,states,mapped)
            elif self.readout=='prefix':
                result = scalr_prefix.predict_one(self.methods,states,mapped)
            elif self.readout=='survival':
                result = scalr_survival.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='quantile':
                result = scalr_quantile.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            elif self.readout=='frontier':
                result = scalr_frontier.predict_one(self.methods,tuple(zip(states,self.frontiers,strict=True)),mapped)
            else:
                result = scalr_wave.predict_one(self.methods,states,mapped)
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

    def predict_received(self,iq,*,reader,bridge,engine=None,source_classes):
        """One already received observation, with its matched frozen models on visible cuda:0."""
        from .scalr_shared_run import mapping
        signal = np.asarray(iq)
        if signal.shape!=(2,256) or signal.dtype!=np.float32 or not np.isfinite(signal).all():
            raise ValueError('Expected one finite float32 received record shaped (2,256)')
        path = self.methods[-1].path
        if path in scalr_local.PAGR_PATHS:
            from .scalr_pagr_legacy import encode
            columns = head_columns(list(source_classes),list(self.methods[0].names))
            return self.predict_one(encode(reader,bridge,engine,columns,signal[None],1,
                                           path=path,include_wave=True))
        if (engine is not None)!=(path=='S1Q1'):
            raise ValueError('Restoration must match the support path')
        columns = head_columns(list(source_classes),list(self.methods[0].names))
        return self.predict_one(mapping(reader,bridge,engine,columns,signal[None],1,
                                        include_wave=self.readout in WAVE))
