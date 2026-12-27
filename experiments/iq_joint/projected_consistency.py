"""One channel-fit and adjoint correction per burst, with optional pre-noise estimate."""
import torch
import cycle_blend as cmx
import period_prior as prior
from iq_inverse import LAGS,delay
from odd_probe import tangent, PARENT, SEED, rms
from folded_edit import product
from panel import PROJECTED_ARMS as KEYS

CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))
CYCLE = "20261227-phase1-iq-cycleblend-wisig-lora-m8-r01"
SPECTRAL = "20261227-phase1-iq-subspace-wisig-lora-m8-r01"


def group_keys(i):
    if i!=0:
        raise ValueError("Only one common channel fit")
    return KEYS


def design(u):
    a = torch.stack([delay(u,k) for k in LAGS],1)
    return torch.cat((a,a.conj()),1)


def predict(a,h):
    return (a*h[:,:,None]).sum(1)


def adjoint(r,h):
    f,g = h[:,:,None].chunk(2,1)
    rows = f.conj()*r[:,None]+g*r[:,None].conj()
    return sum(delay(b,-k) for k,b in zip(LAGS,rows.unbind(1),strict=True))


def coefficients(a,v):
    n = a.size(2)
    gram = product(a.conj(),a.transpose(1,2))/n
    rhs = (a.conj()*v[:,None]).mean(2)
    return torch.linalg.solve(gram+.002*torch.eye(a.size(1),device=a.device),rhs.unsqueeze(2)).squeeze(2)


def correction(z,t):
    u,v = z/rms(z),t/rms(t)
    a = design(u)
    h = coefficients(a,v)
    residual = v-predict(a,h)
    gradient = adjoint(residual,h)/(h.abs().square().sum(1,True)+.05)
    d = .15*tangent(u,gradient,True)
    return rms(z)*d/(1.+(rms(d)/.02).square()).sqrt()


def measure(net,y,keys):
    if y.ndim!=2 or y.size(1)!=net.n or y.dtype!=torch.complex64:
        raise ValueError("Expected native IQ")
    if any(CONFIG[k][1] for k in keys):
        z,period,noise,w,_ = cmx.measure(net,y)
        mixed = cmx.blend("CMX3",z,period,noise,w)
    else:
        z = net.backbone(y)
        w = cmx.coherence(z)
        mixed = None
    updates = {}
    sigma = torch.zeros_like(w)
    if any(CONFIG[k][0] for k in keys):
        estimate,var,_ = prior.outputs(y,net.calibrator,("PWB1",))
        sigma = var.sqrt()
        updates[True] = w*correction(z,estimate["PWB1"])
    if any(not CONFIG[k][0] for k in keys):
        updates[False] = w*correction(z,y)
    waves = {k:(mixed if CONFIG[k][1] else z)+updates[CONFIG[k][0]] for k in keys}
    return z,updates[CONFIG[keys[-1]][0]],w,sigma,waves


class Recovery(cmx.Recovery):
    def __init__(self,key,backbone,n,field=None,calibrator=None):
        if key not in KEYS:
            raise ValueError("Wrong channel projection model")
        super().__init__("CMX3",backbone,n,field)
        self.key = key
        self.calibrator = prior.Prior(n) if calibrator is None else calibrator

    def forward(self,y):
        return measure(self,y,(self.key,))[-1][self.key]


@torch.no_grad()
def grouped(models,y):
    return measure(next(iter(models.values())),y,tuple(models))[-1]
