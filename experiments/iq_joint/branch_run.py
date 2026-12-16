"""Isolate recalibration of N5's prior and repetition, keeping the observation branch intact."""
import sys
import torch
from torch import nn
from torch.nn import functional as F
import action_run as first
from action_n5 import ActionHead
from gain_anchor_run import UnitN5
from panel import BRANCH_ARMS as ARMS

RUN="20261216-phase1-iq-residual-router-wisig-lora-m16-r43"
LOCKED=("BR3","BR4")
ATTENTION=("BR5","BR6")
PAIRED=("BR7","BR8")


class PriorRepeatHead(ActionHead):
    def __init__(self,attention):
        super().__init__(2)
        self.attention=attention
        if attention:
            self.norm=nn.LayerNorm(128)
            self.mix=nn.MultiheadAttention(128,4,batch_first=True,dropout=0.)

    def directions(self,a,b,repeated,z):
        # Keep b in the input and the original N5 sum, remove only its extra adjustment.
        return (a,repeated)

    def encode_blocks(self,x):
        h=self.body(x)
        if self.attention:
            tokens=self.norm(h.transpose(1,2))
            extra=self.mix(tokens,tokens,tokens,need_weights=False)[0]
            h=h+extra.transpose(1,2)
        return h


class BranchModel(UnitN5):
    def __init__(self,row,checkpoint=None):
        if row not in ARMS:
            raise ValueError("Unknown branch row")
        super().__init__("AF0",checkpoint)
        self.locked=row in LOCKED
        if self.locked:
            self.requires_grad_(False)
        self.path=PriorRepeatHead(row in ATTENTION)

    def optimizer_groups(self):
        if self.locked:
            return [dict(params=self.path.parameters(),lr=.00018)]
        return super().optimizer_groups()


def harder_view(embedding,clean,confidence,trace):
    return paired_distance(embedding,clean,confidence,trace[...,11:13].mean(1))


def paired_distance(embedding,clean,confidence,powers):
    # Two consecutive views per physical packet. A high-noise view gets more
    # weight; choose the larger weighted distance separately within each pair.
    with torch.no_grad():
        ratio=powers[:,1]/powers.sum(1).clamp_min(1e-8)
        weight=confidence*(.5+ratio/(ratio+.05))
    distance=1-F.cosine_similarity(embedding,clean.detach())
    return .06*(weight*distance).reshape(-1,2).amax(1).mean()


class BranchStudy:
    def __init__(self,row):
        if row not in ARMS:
            raise ValueError("Unknown branch study")
        self.row=row
        self.arm="AF6" if row in ("BR1","BR3","BR5","BR7") else "AF7"
        self.alignment=harder_view if row in PAIRED else None

    def model(self,arm,checkpoint=None):
        if arm!=self.arm:
            raise ValueError("Inconsistent feedback")
        return BranchModel(self.row,checkpoint)

    def at_step(self,step,total):
        return self.arm

    def feedback_steps(self,total):
        return total if self.arm=="AF7" else 0


def run(stage,side,row=None):
    if stage=="smoke":
        row="BR8"
    study=BranchStudy(row)
    first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
