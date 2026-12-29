"""Compose a published R88 snapshot with the independent, versioned OSR readout."""
import importlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_pagr as front, shared_readout_verifier as rejection

REFERENCE="20261230-phase2-osr-aligned-wisig-s2026092701-r220"
PUBLISHED="20261227-phase2-scalr-neighbor-mix03-s2026092701-r88"
COMMIT="7b9fa1594d96b9d6394f2f081669e4c3a7d52959"


def published(project,c):
    """Import the release with an isolated package name, leaving the local PAMF package untouched."""
    require(c["r88_run"]==PUBLISHED and c["r88_commit"]==COMMIT and c["input_path"]=="S0Q0"
            and c["classifier"]=="R88","Unexpected upstream handoff")
    root=Path(project)/"releases"/(PUBLISHED+"-release")/"experiments/pamf_phase2_practical"
    alias="osr_published_r88_7b9fa159"
    if alias not in sys.modules:
        spec=importlib.util.spec_from_file_location(alias,root/"__init__.py",submodule_search_locations=[str(root)])
        package=importlib.util.module_from_spec(spec)
        sys.modules[alias]=package
        spec.loader.exec_module(package)
    api=importlib.import_module(alias+".scalr_confirm")
    require(Path(api.__file__).resolve().parent==root.resolve(),"Wrong R88 version")
    return api


class System:
    def __init__(self,readout,proposer,osr,*,space):
        head=proposer.methods[-1]
        require(tuple(head.names)==osr.names and tuple(head.ids)==osr.ids and osr.space==space
                and proposer.readout=="neighbor" and head.path=="S0Q0","Registration mismatch")
        self.readout,self.proposer,self.osr=readout,proposer,osr
        self.space=space
        self.names,self.ids=osr.names,osr.ids

    def name(self,mapped):
        require(set(mapped)==set(self.proposer.methods[-1].features)|{"observed_iq"}
                and all(len(v)==1 for v in mapped.values()),"Need a single mapped packet")
        return self.proposer.predict_one(mapped)["winner"]

    def predict_one(self,received,*,method="paired"):
        require(received.shape==(2,256) and received.dtype==np.float32 and np.isfinite(received).all(),
                "Expected a single aligned WiSig packet")
        f,h,x,mapped=self.readout(received[None])
        name=self.name(mapped)
        return self.osr.verify_readout(f,h,x,name,space=self.space,method=method)


def assemble(c,root,n,api,readout):
    require(n in c["stages"] and c["endpoint_ref"]==REFERENCE,"Unknown snapshot")
    store=root.parent/c["classifier_ref"]/"practical"
    proposer=api.Registration.load(store,readout="neighbor",n=n-6,policy_dir=store,
                       correction_dir=store,wave_dir=store,budget_dir=store)
    for state,size,sid in zip(proposer.methods,c["stages"],c["splits"]):
        require(state.version==c["classifier_ref"]+"/S0Q0/"+sid and len(state.names)==size,
                "Stale proposal prefix")
    osr=rejection.load_pagr(root.parent/REFERENCE/"osr",n,lambda iq:readout(iq)[:3],capsule=c["capsule"])
    return System(readout,proposer,osr,space=front.INPUT)


def load(config,n):
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    c,rt,root=runtime(config)
    check_config(c)
    require(c["verifier"]=="aligned_joint_endpoint","Unexpected joint configuration")
    api=published(rt["project"],c)
    shared,_,_=front.frontend(c,rt,share_raw=True,with_proposal=True)
    return assemble(c,root,n,api,shared)
