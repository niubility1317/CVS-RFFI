"""Stateless WiSig PGT2-E, PAMF, SCALR and R220 OSR scoring on one received packet.

Run with the frozen R220 release on PYTHONPATH. This module accesses enrollment
snapshots only. Comparisons with past predictions belong to the experiment driver.
"""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import read,require
from .milkr.prior_fusion import head_columns
from .scalr_dual import E_RUN,folder,load_pgt2,restore
from .scalr_paired_handoff import load,prepare,candidates
from .scalr_pilot import _freeze
from .scalr_verified_choice import packet_inputs,verified_routes


POLICIES=('raw','orig_direct','originals','route_agreement','route_strict','route_selective','hold_consensus')
OSR_RELEASE='20261230-phase2-osr-aligned-wisig-s2026092701-r220'


@dataclass(frozen=True)
class Frontend:
    reader: object
    bridge: object
    net: object
    columns: object

    @classmethod
    def load(cls,cfg,rt):
        from experiments.osr import aligned_pagr as gate
        require(cfg['seed']==2026092701 and cfg['aligned']==gate.E_RUN==E_RUN and
                cfg['recipe']==gate.RECIPE,'Wrong PAGR or PAMF side')
        reader,bridge,_=_freeze(cfg,rt)
        net=load_pgt2(cfg,rt,'cuda:0',aligned_run=E_RUN)
        cols=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
        return cls(reader,bridge,net,cols)

    def extract(self,received):
        require(received.shape==(2,256) and received.dtype==np.float32 and np.isfinite(received).all(),
                'Expected one aligned WiSig packet')
        iq=received[None]
        rec=restore(self.net,iq,1)
        return self.project_pair(iq,rec)

    def project_pair(self,iq,rec,prepared=None):
        from experiments.osr import aligned_pagr as gate
        from experiments.osr.gallery import views
        branches={}
        native=[]
        def encode(x,restored):
            require(restored not in branches,'Repeated PAMF branch')
            if prepared is None:
                f,extra=gate.parent.encode(self.reader,x,'cuda:0',1)
            else:
                require(np.array_equal(x,rec if restored else iq),'Incorrect phase/readout association')
                f,extra=prepared[int(restored)]
            # SCALR uses the source reference mapping on both PAMF paths.
            mapped=self.bridge.transform(f,restored=False,old_columns=self.columns)
            branches[restored]=dict(mapped,observed_iq=iq)
            if restored:
                # OSR instead expects its own paired mapping on this side.
                mapped=self.bridge.transform(f,restored=True,old_columns=self.columns)
            else:
                native.append(views(f,f)[:,:8].reshape(1,-1))
            return mapped,f,extra
        features=gate.parent.extract(iq,rec,encode)
        require(set(branches)=={False,True} and len(native)==1,'Missing simultaneous evidence')
        fields=gate.paired(iq,rec)
        vector=np.column_stack((native[0],iq.reshape(1,512)))
        return (branches[False],branches[True]),(features,fields,vector)

    def osr_only(self,received):
        require(received.shape==(1,2,256),'Expected one observation')
        return self.extract(received[0])[1]


def nominations(item,scores,names,sid):
    """Only the same record's classifier output and same-column verification scores."""
    _,table,named,routes=packet_inputs(item,scores,names,sid)
    out={key:(named[key],table[0,named[key]]) for key in ('raw','orig_direct','originals')}
    out.update({k:routes[k] for k in ('route_agreement','route_strict','route_selective')})
    out['hold_consensus']=verified_routes(named,table,routes)['hold_consensus']
    return {key:(int(p[0]),float(s[0])) for key,(p,s) in out.items()}


@dataclass(frozen=True)
class Snapshot:
    frontend: Frontend
    classifier: object
    verifier: object
    sid: str

    @classmethod
    def load(cls,frontend,cfg,home,n,*,cached=False):
        from experiments.osr.shared_readout_verifier import load_pagr
        u=cfg['units'][0]
        sid=u['splits'][cfg['sessions'].index(n)]
        def leaf(name):
            return folder(Path(home)/cfg[name],u)
        model=load(leaf('reference'),leaf('cached'),n=n,split_id=sid,steering_dir=leaf('prior'),
                   continuity_dir=leaf('source_pair'),trust_dir=leaf('prior_weight'),
                   stack_dir=leaf('calibration'),memory_dir=leaf('memory_source'),originals_dir=leaf('source'))
        endpoint=load_pagr(Path(home)/OSR_RELEASE/'osr',n+6,frontend.osr_only,capsule=u['capsule_id'])
        head=model.previous.pair.raw.methods[-1]
        require(tuple(head.names)==tuple(endpoint.names) and tuple(head.ids)==tuple(endpoint.ids),
                'Classifier and verifier do not have the same enrolled observations')
        return cls(frontend,prepare(model,cached=cached),endpoint,sid)

    def evaluate(self,payload):
        """Use a supplied same-packet readout and this prefix only."""
        from experiments.osr.shared_readout_verifier import RULES
        (a,b),side=payload
        t=perf_counter()
        item=candidates(self.classifier,a,b)
        elapsed=perf_counter()-t
        t=perf_counter()
        z=self.verifier.block(*side,space=self.verifier.space)
        require(z.shape==(1,len(self.verifier.names),len(RULES)),'Wrong verifier columns')
        results={}
        for label,rule in [('R182','locked_clipped'),('R220','locked_history_paired')]:
            results[label]=nominations(item,z[0,:,RULES.index(rule)],self.verifier.names,self.sid)
        return results,item,z[0],elapsed,perf_counter()-t

    def predict_one(self,iq,*,method='hold_consensus',gate='R220'):
        """Operational entry point. No query file, prior predictions or prior packet are needed."""
        if method not in POLICIES or gate not in ('R182','R220'):
            raise ValueError('Unsupported verification policy')
        output,item,_,_,_=self.evaluate(self.frontend.extract(iq))
        j,margin=output[gate][method]
        name=self.verifier.names[j]
        return dict(accepted=margin>=0,identity=name if margin>=0 else None,margin=margin,
                    candidate=name,raw=item['raw_winner'],closed=item['winner'],
                    classes=item['classes'],coordinate_version=item['coordinate_version'])
