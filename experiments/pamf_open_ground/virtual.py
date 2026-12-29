"""Train-fold-conditioned virtual identities from common short/long response directions."""
import numpy as np
import torch
from torch.nn import functional as F

SEED = 2026122907
MODES = ('mix','random','physics')
GROUPED = ('spread','siblings','spreadhalf','sibhalf')
FAMILY = ('anonrand','kinphys','kinrand')+GROUPED


def family_cycle(rng,kind):
    """Pair related proxies or draw one from each family. One use of each profile."""
    if kind not in GROUPED:
        return rng.permutation(24).reshape(6,4)
    profiles=np.stack([rng.permutation(6)*4+p for p in range(4)])
    pairs=np.stack([rng.permutation(4) for _ in range(3)])
    if kind in ('siblings','sibhalf'):
        # The two rows of each round partition four families into two pairs.
        return np.stack([profiles[p,2*i:2*i+2].ravel()
                         for i,order in enumerate(pairs) for p in order.reshape(2,2)])
    return profiles.T

# Reference coefficients and linear convolution from the project's analytic note
# docs/analysis/PAMF_VIRTUAL_TX_20261228/verify_geometry.py.
def reference():
    # IEEE Std 802.11a-1999, 17.3.3, eqs. (6) and (8), bins -26,...,26.
    k = np.arange(-26, 27)
    active = (k != 0) & (k % 4 == 0)
    short = np.zeros(k.size, dtype=complex)
    signs = np.array([1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1])
    short[active] = signs * (1 + 1j) * np.sqrt(13 / 6)
    long = np.array([
        1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1,
        0,
        1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1,
    ], dtype=complex)
    np.testing.assert_allclose([np.vdot(x, x) for x in (short, long)], [52, 52])
    assert np.count_nonzero(long) == 52 and long[26] == 0
    return k, active, short / np.sqrt(52), long / np.sqrt(52)


def nonlinear(coeff, order):
    # Fourier coefficients of x |x|^(order-1) for a periodic analytic reference.
    power = np.convolve(coeff, coeff[::-1].conj())
    out = coeff
    for _ in range((order - 1) // 2):
        out = np.convolve(out, power)
    lo = (out.size - coeff.size) // 2
    return out[lo:lo + coeff.size]



def profiles(kind):
    """First-order post-equalization relative response. One fixed row per hardware proxy."""
    if kind not in MODES:
        raise ValueError('Unregistered proxy family')
    rng = np.random.default_rng(SEED)
    k,keep,short,long = reference()
    def difference(a,b):
        return a[keep]/short[keep]-b[keep]/long[keep]
    iq = difference(short[::-1].conj(),long[::-1].conj())
    pa = difference(nonlinear(short,3),nonlinear(long,3))
    # Remove the common complex gain before combining the directions.
    axes = np.stack([iq,pa,pa*np.exp(-2j*np.pi*k[keep]/80)])
    axes -= axes.mean(1,keepdims=True)
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    def gaussian(n):
        return rng.standard_normal((24,n))+1j*rng.standard_normal((24,n))
    p = gaussian(3) @ axes
    if kind == 'random':
        p = gaussian(12)
    p -= p.mean(1,keepdims=True)
    p /= np.linalg.norm(p,axis=1,keepdims=True)
    return k[keep],p


def normalize(x):
    return x / x.abs().square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-8)


class Bank:
    """All statistics come from the 12 training domains, four allowed TX and 70 L records."""
    @torch.no_grad()
    def __init__(self,train,kind):
        if tuple(train.shape)!=(12,4,70,2,256) or not torch.isfinite(train).all():
            raise ValueError('Expected the fixed strict L training fold')
        self.rng=np.random.default_rng(SEED+1)
        x=normalize(torch.complex(train[...,0,:],train[...,1,:]))
        self.cells=x.mean(2)
        self.domain=self.cells.mean(1)
        self.residual=(x-self.cells[:,:,None]).reshape(12,280,256)
        self.related=kind in ('kinphys','kinrand')+GROUPED
        self.kind=kind
        strength=.5 if kind in ('spreadhalf','sibhalf') else 1.
        response = (('random' if kind.endswith('rand') or kind in GROUPED else 'physics') if kind in FAMILY else kind)
        bins,shape=profiles(response)
        k=torch.tensor(bins.tolist(),device=x.device)
        v=torch.tensor(shape.tolist(),device=x.device,dtype=x.dtype)
        phase=torch.arange(200,device=x.device)[:,None]*k[None,:]*(2*torch.pi/80.)
        basis=torch.polar(torch.ones_like(phase),phase)
        # [20,180) contains two integer 80-sample periods. Use the actual L-domain
        # response to translate fractional distortions to the observed input units.
        tones=self.domain[:,20:180] @ basis[20:180].conj()/160
        waves=(v[None,:,:]*tones[:,None,:]) @ basis.T
        edge=torch.arange(200,device=x.device)
        window=(torch.minimum(edge,199-edge)/20.).clamp(max=1)
        perturb=F.pad(waves*window,(0,56))
        # Signal power of device means relative to domain mean, within the measured band.
        offsets=(self.cells-self.domain[:,None])[:,:,20:180] @ basis[20:180].conj()/160
        fluctuation=(offsets @ basis.T)*window
        scale=fluctuation.abs().square().sum(-1).div(256).mean().sqrt()
        if not torch.isfinite(scale) or float(scale)<=1.e-7 or (tones.abs().sum(1)<1.e-6).any():
            raise ValueError('Insufficient observed training response')
        self.delta=strength*scale*normalize(perturb)
        # The family component is the same fold's L-domain TX-centroid deviation,
        # never an individual labeled packet with a second conflicting label.
        if self.related:
            parent = torch.arange(24,device=x.device)%4
            shared = .75*(self.cells[:,parent]-self.domain[:,None,:])
            self.delta = self.delta+shared
        self.stats=dict(relative_rms=float(scale),minimum_tone_energy=float(tones.abs().square().sum(1).min()),
                        domains=12,records=3360,profiles=24,seed=SEED,kind=kind,
                        parent_fraction=.75 if self.related else 0.,response_multiplier=strength,
                        final_rms=float(self.delta.abs().square().mean().sqrt()))
        self.draws=np.zeros(24,dtype=int)
        self.cycle=[]

    @torch.no_grad()
    def batch(self,d,e,partners=None):
        if d//3==e//3 or d%3==e%3:
            raise ValueError('Need different training receivers and dates')
        if not self.cycle:
            self.cycle=list(family_cycle(self.rng,self.kind))
        who=self.cycle.pop()
        self.draws[who]+=1
        identities=torch.tensor(who.tolist(),device=self.delta.device)
        samples=[]
        for side,domain in enumerate((d,e)):
            donors=torch.tensor(self.rng.choice(280,(4,3),replace=False).tolist(),device=self.delta.device)
            if partners is None:
                noise=self.residual[domain,donors]
                values=normalize(self.domain[domain]+self.delta[domain,identities,None,:]+noise)
            else:
                src=torch.tensor([int(domain),int(partners[side]),int(domain)],
                                 dtype=torch.long,device=self.delta.device)
                noise=self.residual[src[None,:],donors]
                values=normalize(self.domain[src]+self.delta[src[None,:],identities[:,None]]+noise)
            samples.append(torch.stack([values.real,values.imag],dim=2))
        return torch.stack(samples).reshape(24,2,256)


def identity_loss(emb):
    """Four ephemeral prototypes in each direction. No synthetic output class."""
    a,b=F.normalize(emb,dim=-1).reshape(2,4,3,160)
    y=torch.arange(4,device=a.device).repeat_interleave(3)
    def predict(x,z):
        sim=z.flatten(0,1)@F.normalize(x.mean(1),dim=-1).T
        return F.cross_entropy(12*sim,y), (sim.argmax(1)==y).float().mean()
    ab,pa=predict(a,b)
    ba,pb=predict(b,a)
    return .5*(ab+ba),.5*(pa+pb)
