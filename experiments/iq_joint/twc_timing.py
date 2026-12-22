"""Joint timing distillation and structured reallocation of the observation front."""
import torch
from torch import nn
from torch.nn import functional as F

from cycle_posterior import Axial
from iq_inverse import Residual
from panel import TIMING_CAPACITY_ARMS as KEYS
from sfx5_mobile import rms
from sfx5_observation import CompressedContext
import twc_frequency as freq


CONFIG = dict(zip(KEYS,(
    (width,depth,loss)
    for width,depth in ((48,2),(48,4),(96,2),(96,4))
    for loss in ("signal","response","stage")
),strict=True))
NAMES = freq.prior.modes.mp.NAMES[:-1]+("timing","aligned","tail","timing_agreement","gradient")


class TimingStudent(freq.FrequencyStudent):
    def __init__(self,key,n,source=None):
        super().__init__("FRQ9",n,source)
        width,depth,_ = CONFIG[key]
        # The same early timing network is randomly initialized for all matched arms.
        # Neither the 96-channel teacher nor a dataset-dependent if-branch survives.
        with torch.random.fork_rng(devices=[]):
            native = self.base.base
            native.align = nn.Sequential(nn.Conv1d(6,40,8,4,2),
                                          *[Residual(40,d) for d in (1,4,16)])
            native.shift = nn.Sequential(nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(320,24),
                                          nn.SiLU(),nn.Linear(24,2))
            native.correct = nn.Conv1d(40,8,1)
            nn.init.zeros_(native.correct.weight)
            nn.init.zeros_(native.correct.bias)
        if width!=48:
            with torch.random.fork_rng(devices=[]):
                self.base.context.kernel = CompressedContext(self.base.context.kernel,width)
        if depth==4:
            with torch.random.fork_rng(devices=[]):
                self.layers = nn.Sequential(*self.layers[:2],Axial(64,True),Axial(64,False),
                                            *self.layers[2:])

    def align_wave(self,y):
        # Only this path is used at inference. The teacher's offsets never enter it.
        z,_,logits,_ = self.base.parts(y,"context")
        return z,logits

    def observe(self,y):
        return self.align_wave(y)


def groups(net):
    early,late = freq.groups(net)
    t = net.base.base
    timing = nn.ModuleList([t.align,t.shift,t.correct]).requires_grad_(True)
    return early,late+list(timing.parameters())


def teaching_inputs(data,estimate,logits,progress):
    # Give the small timing head a 480-step warm-up. Follow its own estimates
    # completely from step 1200 onward, including every evaluation forward.
    if progress>=.25:
        return estimate,logits
    alpha = max(0.,(progress-.10)/.15)
    return torch.lerp(data["initial"],estimate,alpha),torch.lerp(data["logit"],logits,alpha)


def objective(net,key,aux,data,reader,transform,side,progress,*,return_scores=False):
    y = data["y"]
    candidate,logits = net.align_wave(y)
    inputs = teaching_inputs(data,candidate,logits,progress)
    parts = net.details(y,*inputs)
    style = CONFIG[key][-1]
    aux_scale = 1.
    if style=="stage":
        aux_scale = 1.-.85*max(0.,(progress-.5)*2)
    loss,log,scores = freq.prior.modes.mp.previous.objective(
        net,"PWC0",aux,data,reader,transform,side,progress,details=parts,
        clean_count=len(y)//13,signal_kd=.012 if style=="signal" else .032,
        auxiliary_scale=aux_scale,return_scores=True)
    target = data["logit"].softmax(1)
    timing = F.kl_div(logits.log_softmax(1),target,reduction="batchmean")
    error = ((candidate-data["initial"])/rms(y)).abs().square()
    whole = error.mean()
    tail = error[:,-24:].mean()
    timing_weight = .3 if progress<.10 else .12
    loss = loss+timing_weight*timing+.3*whole+.06*tail
    matched = (logits.argmax(1)==target.argmax(1)).float().mean()
    log = torch.cat((loss.detach().view(1),log[1:],timing.detach().view(1),
                            whole.detach().view(1),tail.detach().view(1),matched.view(1)))
    return (loss,log,scores) if return_scores else (loss,log)


def accumulate(net,key,aux,data,reader,transform,side,progress):
    return freq.prior.accumulate(net,key,aux,data,reader,transform,side,progress,
                                 objective_fn=objective)
