"""Matched B/C draws of the full amplitude-equivalent joint study."""
import sys
import action_run as first
from action_seeds_run import SEEDS
from gain_anchor_run import AnchorStudy
from panel import ANCHOR_REPEATS as ARMS

RUN="20261216-phase1-iq-gain-repeats-wisig-lora-m32-r42"


def run(stage,side,row=None):
    if stage=="smoke":
        row="AX5C"
    if row not in ARMS:
        raise ValueError("Unknown anchor replication")
    study=AnchorStudy(row[:-1])
    first.run(stage,side,study.arm,row=row,seed=SEEDS[row[-1]],run_id=RUN,study=study)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
