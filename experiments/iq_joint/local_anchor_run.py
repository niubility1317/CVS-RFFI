"""Factorial transfer of prior clean anchors, N5 update scope and local receiver actions."""
import sys
import torch
import action_run as first
import bindings as b
import cross_replay_run as cross
import gain_anchor_run as anchors
import noise_action_run as na
import student_run as st
from fit import load, policy
from measure_run import predict_native
from panel import LOCAL_ANCHOR_ARMS as ARMS

RUN="20261216-phase1-iq-local-anchors-wisig-lora-m20-r55"


def config(row):
    if row not in ARMS:
        raise ValueError("Unknown local-anchor arm")
    i=ARMS.index(row)
    group=i//2
    return ("frozen","context","context","full","full")[group],group%2==0,"RS5" if i%2 else "RS1"


class AnchoredN5(na.LocalN5):
    def __init__(self,row,checkpoint=None):
        scope,_,partner=config(row)
        super().__init__("NA13" if partner=="RS5" else "NA12",checkpoint)
        if scope in ("context","full"):
            self.context.requires_grad_(True)
        if scope=="full":
            self.base.requires_grad_(True)
            self.repeat.requires_grad_(True)

    def optimizer_groups(self):
        groups=super().optimizer_groups()
        active=[p for m in (self.base,self.context,self.repeat) for p in m.parameters()
                if p.requires_grad]
        if active:
            groups.append(dict(params=active,lr=.000012))
        return groups


class AnchorStudy(na.LocalStudy):
    def __init__(self,row):
        self.scope,self.anchor,self.partner=config(row)
        super().__init__("NA13" if self.partner=="RS5" else "NA12")
        self.row=row

    def model(self,arm,checkpoint=None):
        if arm!="AF0":
            raise ValueError("Use the original N5")
        return AnchoredN5(self.row,checkpoint)

    def clean_backward(self,g,ref,student,project,side,batch,cache):
        # Use the two clean losses from AX7, without changing the physical IQ scale.
        if self.anchor:
            anchors.AnchorStudy("AX7").clean_backward(g,ref,student,project,side,batch,cache)

    def check_gradient(self,g):
        super().check_gradient(g)
        if self.scope!="frozen" and not any(p.grad is not None and p.grad.norm()>0
                                            for p in g.context.parameters()):
            raise ValueError("No context gradient")
        if self.scope=="full" and not any(p.grad is not None and p.grad.norm()>0
                                          for p in g.base.parameters()):
            raise ValueError("No base gradient")


def run(stage,side,row=None):
    if stage=="smoke":
        row="AC09"
    study=AnchorStudy(row)
    if stage in ("train","score","smoke"):
        if stage=="smoke":
            src,origin=st.joint.origin(side)
            for old in ("RS1","RS5"):
                cross.reference(side,src,origin,old)
        return first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)
    if stage!="predict":
        raise ValueError("Bad local-anchor stage")
    folder=b.RUNS/RUN/side/row
    src,origin=st.joint.origin(side)
    meta=b.read(folder/"frozen.json")
    expected=dict(st.meta(side,src,origin),stage=row,teacher=True,student_to_g=False,
                  g_updated=True,f_updated=True,feedback_steps=0)
    if any(meta[k]!=v for k,v in expected.items()):
        raise ValueError("Wrong local-anchor checkpoint")
    reader=cross.reference(side,src,origin,study.partner)
    n5=load(origin/"final.pt",st.ActionN5("AF0")).cuda().eval().requires_grad_(False)
    net=load(folder/"final.pt",study.model("AF0")).cuda().eval().requires_grad_(False)
    predict_native(side,row,folder,net,reader_path=folder/"reader.pt",cross=(n5,reader))


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        st.joint.N5_RUN=st.WISIG_PARENT
    run(*sys.argv[1:])
