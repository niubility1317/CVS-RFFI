"""Packet-local content matching inside the two PGT2 waveform updates."""
import torch
from torch import nn
from torch.nn import functional as F

from cross_equalizer import advance, distance, grouped, rms
from panel import PACKET_MEMORY_ARMS as KEYS

PARENT = "PGT2"
CONFIG = dict(zip(KEYS,((False,10),(True,10),(False,40),(True,40)),strict=True))
FIELDS = ("loss","wave","guidance","feature","hold","reference_error","change","grad")


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Unknown memory fit")
    return KEYS[i:i+1]


class Memory(nn.Module):
    """Attend to 32 real intervals of this packet. Exclude axial padding."""
    def __init__(self,read,n):
        super().__init__()
        self.read = read
        self.length = n//4
        self.norm = nn.LayerNorm(64)
        self.query = nn.Linear(64,64,bias=False)
        self.kv = nn.Linear(64,128,bias=False)
        self.gate = nn.Linear(64,64)
        self.out = nn.Linear(64,24,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,h):
        b,c,t,p = h.shape
        x = self.norm(h.flatten(2)[:,:,:self.length].transpose(1,2))
        landmarks = x.reshape(b,32,-1,c).mean(2)
        def split(y):
            return y.reshape(b,-1,4,16).transpose(1,2)
        query = split(self.query(x))
        key,value = (split(z) for z in self.kv(landmarks).chunk(2,2))
        prob = (.25*(query@key.transpose(-1,-2))).softmax(-1)
        # Reject the common response. A constant value field produces no edit.
        match = prob@(value-value.mean(2,keepdim=True))
        local = match.transpose(1,2).reshape(b,self.length,c)
        step = self.out(local*self.gate(x).sigmoid()).transpose(1,2)
        return self.read(h)+F.pad(step,(0,t*p-self.length)).reshape(b,24,t,p)


def adapt(core,key):
    core.eval().requires_grad_(False)
    if CONFIG[key][0]:
        core.core.read = Memory(core.core.read,core.n)
    core.core.read.requires_grad_(True)
    return core.eval()


def objective(out,old,y,signal,x,kind,reader):
    anchor = torch.where((kind==2)[:,None],advance(signal),signal)
    e = distance(out,x,anchor)
    reference = distance(old,x,anchor)
    noisy = (kind!=0).float()
    def mean(z):
        return (noisy*z).sum()/noisy.sum()
    with torch.no_grad():
        teacher,h0 = reader(x)
        weight = teacher.softmax(1).amax(1)
    logits,feat = reader(out)
    soft = F.kl_div((logits/2).log_softmax(1),(teacher/2).softmax(1),reduction="none").sum(1)*4
    cosine = 1.-F.cosine_similarity(feat.flatten(1),h0.flatten(1),dim=1)
    guide = mean(weight*soft)
    feature = mean(weight*cosine)
    size = (rms(out-old)/rms(y)).flatten()
    hold = (size.square()*(1.+15.*(1.-noisy))).mean()
    wave = mean(e)
    loss = wave+.05*(guide+.6*feature)+2.*hold
    return loss,torch.stack((loss,wave,guide,feature,hold,mean(reference),mean(size))).detach()
