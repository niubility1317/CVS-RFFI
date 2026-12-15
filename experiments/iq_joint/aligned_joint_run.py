"""Repeat only the six affected WiSig joint rows, preserving the original N5."""
import sys
from joint_n5_run import ARMS, run, policy

RUN = "20261215-phase1-iq-aligned-joint-wisig-m6-r34"


if __name__=="__main__":
    if sys.argv[2]!="wisig":
        raise ValueError("This correction is limited to WiSig")
    policy()
    run(*sys.argv[1:],run_id=RUN)
