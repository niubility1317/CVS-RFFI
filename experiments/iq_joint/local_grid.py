"""Calibrate N5 at three block sizes under two clean or low-risk protection schemes."""
import torch
from calibration import Calibration, SEED, BATCH, EPOCHS
from panel import LOCAL_ARMS as ARMS

RUN = "20261215-phase1-iq-local-grid-wisig-lora-m24-r24"
WIDTHS = (16,64,256)


def spec(arm):
    i = ARMS.index(arm)
    return WIDTHS[i//4],i%2==1,i%4>=2


def make(arm):
    width,complex_gain,_ = spec(arm)
    head = Calibration("V3" if complex_gain else "V2")
    head.width = width
    return head


def criterion(arm,coeff,stats):
    a,beta = coeff
    aa,bb,rr,noise,cr,ci,ur,ui,vr,vi = stats.unbind(1)
    c,u,v = torch.complex(cr,ci),torch.complex(ur,ui),torch.complex(vr,vi)
    change = a.abs().square()*aa + beta.abs().square()*bb + 2*(a.conj()*beta*c).real
    # For clean records the teacher is exactly the frozen N5 waveform.
    # The soft variant also shrinks the target increment in low-noise blocks.
    scale = noise/(rr+noise+1e-6) if spec(arm)[2] else (noise>0).float()
    err = scale.square()*rr + change - 2*scale*(a.conj()*u+beta.conj()*v).real
    return ((err+.05*change)/(rr.mean(1,True)+1e-4)).mean()
