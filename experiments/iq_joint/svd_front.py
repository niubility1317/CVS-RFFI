"""Single packet empirical and analytic shrinkage before the fixed restoration network."""
import torch
from torch import nn
from torch.nn import functional as F
from cycle_field import PERIOD
from folded_edit import product
from band_repair import rms
from panel import SVD_FRONT_ARMS as KEYS

PARENT = "BTL1"
SEED = 2026122737
STEPS = 2400
CONFIG = dict(zip(KEYS,((False,1.),(True,1.),(False,.5),(True,.5)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("Only one paired spectral estimator")
    return KEYS


def decompose(x,p):
    X = x.reshape(len(x),-1,p)
    eig,basis = torch.linalg.eigh(product(X,X.mH)/p)
    values = eig.clamp_min(0.)
    power = torch.fft.fft(x,norm="ortho").abs().square().sort(1).values
    m = X.size(1)
    h = torch.stack((values[:,0],values[:,m//4],values[:,m//2],values[:,-2],values[:,-1],
                     power[:,x.size(1)//8],power[:,x.size(1)//4],power[:,x.size(1)//2]),1)
    return values,basis,product(basis.mH,X),(h+1.e-8).log()*.2


def optimal(values,noise,beta):
    # Squared singular values are divided by the column count.
    inside = (values-(1.+beta)*noise).square()-4.*beta*noise.square()
    keep = values>noise*(1.+beta**.5)**2
    return (inside.clamp_min(0.).sqrt()/values.clamp_min(1.e-10)).clamp_max(1.)*keep


class Calibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.power = nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
        self.gain = nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,values,context):
        logvar = -F.softplus(4.+self.power(context))
        var = logvar.detach().exp()
        feature = torch.cat((context[:,None].expand(-1,values.size(1),-1),
                         (values+1.e-8).log().unsqueeze(2)*.2,
                         (values/(values+var+1.e-9)).unsqueeze(2)),2)
        return logvar,self.gain(feature).squeeze(2).sigmoid()


def outputs(y,calibrator,keys):
    if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1) not in PERIOD:
        raise ValueError("Expected the original complex IQ packet")
    n = y.size(1)
    p = PERIOD[n]
    width = n//p*p
    scale = rms(y)
    def block(t):
        val,basis,modes,h = decompose(t/scale,p)
        logvar,learned = calibrator(val,h)
        theory = optimal(val,logvar.exp(),val.size(1)/p)
        def synth(gain):
            return scale*product(basis,modes*gain[:,:,None]).flatten(1)
        return {e:synth(learned if e else theory) for e in {CONFIG[k][0] for k in keys}},logvar.exp(),learned
    pred,variance,gain = block(y[:,:width])
    if n!=width:
        other,_,_ = block(y[:,-width:])
        j = n-width
        pred = {e:torch.cat((u[:,:j],.5*(u[:,j:]+other[e][:,:-j]),other[e][:,-j:]),1) for e,u in pred.items()}
    return {k:torch.lerp(y,pred[CONFIG[k][0]],CONFIG[k][1]) for k in keys},variance,gain


class Recovery(nn.Module):
    def __init__(self,key,backbone,n,calibrator=None):
        super().__init__()
        if key not in KEYS or n not in PERIOD:
            raise ValueError("Unexpected SVD model")
        self.key,self.n,self.backbone = key,n,backbone
        self.calibrator = Calibrator() if calibrator is None else calibrator

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong native representation")
        inputs,_,_ = outputs(y,self.calibrator,(self.key,))
        return self.backbone(inputs[self.key])


@torch.no_grad()
def grouped(models,y):
    model = next(iter(models.values()))
    inputs,_,_ = outputs(y,model.calibrator,tuple(models))
    return {k:model.backbone(t) for k,t in inputs.items()}


@torch.no_grad()
def design(y,s):
    if y.shape!=s.shape or y.ndim!=2 or y.size(1) not in PERIOD:
        raise ValueError("Mismatched pre-noise source")
    p = PERIOD[y.size(1)]
    width = y.size(1)//p*p
    scale = rms(y)
    rows = []
    for start in sorted({0,y.size(1)-width}):
        a,b = (t[:,start:start+width]/scale for t in (y,s))
        val,basis,modes,h = decompose(a,p)
        truth = product(basis.mH,b.reshape(len(y),-1,p))
        cross = (truth*modes.conj()).real.mean(2)
        noise = (a-b).abs().square().mean(1,True)
        rows.append((val,h,cross,noise))
    return tuple(torch.cat(t) for t in zip(*rows,strict=True))


def objective(model,values,h,cross,noise):
    logvar,gain = model(values,h)
    power = F.smooth_l1_loss(logvar,noise.clamp(1.e-8,1.).log(),beta=.5)
    best = (cross/values.clamp_min(1.e-8)).clamp(0.,1.)
    # Excess squared error relative to the bounded optimum of each real gain.
    excess = ((gain-best)*(values*(gain+best)-2.*cross)).mean(1,True)
    wave = (excess/(noise+.001)).mean()
    return power+wave,torch.stack((power,wave)).detach()
