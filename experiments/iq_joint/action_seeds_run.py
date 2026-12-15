"""Repeat the complete action matrix; match both student paths on unmodified N5."""
import sys
import action_run as first
from panel import ACTION_REPEATS as ARMS

RUN="20261216-phase1-iq-action-seeds-wisig-lora-m44-r40"
SEEDS={"A":2026121681,"B":2026121682,"C":2026121683}


def run(stage,side,row=None):
    if stage=="smoke":
        return first.run(stage,side,seed=SEEDS["C"],run_id=RUN)
    if row not in ARMS:
        raise ValueError("Unregistered action replication")
    return first.run(stage,side,row[:-1],seed=SEEDS[row[-1]],row=row,run_id=RUN)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
