"""Separate low-elevation frequency from independent draws, with one frozen reader."""
import sys

import torch
import bindings as b
import action_run as first
from fit import policy
from frozen_guide_run import FrozenStudy
from panel import LOCKED_FACTORIAL_ARMS as ARMS
from unified_g_run import UnifiedStudy

RUN="20261217-phase1-iq-locked-factorial-wisig-lora-m12-r58"
STRATEGIES=("balanced_new","replay","uniform","balanced_new","replay","fresh")


class LockedStudy(UnifiedStudy):
    begin_reader=FrozenStudy.begin_reader
    end_reader=FrozenStudy.end_reader

    def __init__(self,row):
        if row not in ARMS:
            raise ValueError("Unknown locked-reader row")
        i=ARMS.index(row)
        super().__init__("UG16")
        self.strategy=STRATEGIES[i]
        self.physical_reference=i>=2

    def objectives(self,ref,project,side,batch,teacher,pred,z,identity):
        if not self.physical_reference:
            return identity
        _,x,_,signal,offset,_=batch
        with torch.no_grad():
            # Match the exact reference used for waveform reconstruction.
            target=torch.where(offset[:,None].bool(),x,signal)
            prior,_=b.forward(ref,project(target),side)
            probability=prior.softmax(1)
            overlap=(probability*teacher.softmax(1)).sum(1)
        kl=torch.nn.functional.kl_div(pred.log_softmax(1),probability,reduction="none").sum(1)
        return identity+.10*(overlap*kl).mean()


def run(stage,side,row=None):
    if stage=="smoke":
        row="RV3"
    study=LockedStudy(row)
    first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
