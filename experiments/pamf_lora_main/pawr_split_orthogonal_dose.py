"""Independent dose control on orthogonal phase and envelope corrections from 2183."""
import argparse
from pathlib import Path

import torch

from . import pawr_split_dose_equations as d
from . import pawr_split_moment_inversion as m

PARENT="20261212-phase1-pawr-moment-inversion-lora-wisig-s2026122183-r01"
COMMIT="5d288aa480b3c727a84d04e1e2ed7890c0b647dd"


class PhaseEnvelope:
    tag="PAWR_ORTHOGONAL_DOSE"
    control="fixed2183"
    centered_control=False
    parents=dict(moment=PARENT,phase=d.rr.PHASE)

    @staticmethod
    def load(project,side):
        folder=project/"runs"/PARENT
        if (folder/"CODE_COMMIT").read_text().strip()!=COMMIT:
            raise ValueError("Incorrect moment parent")
        ck=torch.load(folder/side/"fields.pt",map_location="cpu",weights_only=True)
        if (ck["side"],ck["parent"],ck["seed"],ck["steps"],ck["train"])!=(side,m.PARENT,m.SEED,m.STEPS,1800):
            raise ValueError("Wrong domain or moment training contract")
        angles=[]
        for arm,widths in zip(ck["models"],ck["widths"],strict=True):
            branch=[]
            for weights,width in zip(arm,widths,strict=True):
                net=d.c.Estimator(width,7)
                net.load_state_dict(weights,strict=True)
                branch.append(net.eval().requires_grad_(False).cuda())
            angles.append(branch)
        if len(angles)!=2 or any(len(v)!=2 for v in angles):
            raise ValueError("Expected both matched pairs of moment operators")
        return angles,d.rr.load_phase(project,side)

    @staticmethod
    def features(states,ref,axis,frame,weights,heads):
        field,phase=heads
        original=m.fields(states,ref,field)[:,0]
        width=d.magnitude(axis)
        prior=axis/width.clamp_min(1e-8)[...,None]
        slow=d.rr.phase_field(states,ref+axis.flatten(1),axis,phase)
        # Each path has its own reliability floor. No projection onto the other arm and no forced split.
        floor=.015*d.rms(ref)[:,None,None]
        response=original/(d.magnitude(original).square()+floor.square()).sqrt().clamp_min(1e-7)[...,None]
        atoms=torch.cat((prior[:,:,None],response.transpose(1,2),slow[:,:,None]),2)
        atoms=atoms*(width>1e-8)[:,:,None,None]
        return atoms,width,original

    @staticmethod
    def original(axis,fields,idx):
        return m.direct_step(axis,fields)[0]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing phase and envelope outputs")
    d.run(args.project,args.side,out,PhaseEnvelope)
    print(PhaseEnvelope.tag+"_U_COMPLETE",args.side,flush=True)
