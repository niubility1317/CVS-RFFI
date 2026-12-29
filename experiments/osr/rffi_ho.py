"""HoRFFI SVIB, WiSig 256-point implementation. Explicit, fixed choices in rffi_ground.json."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_phase2_practical.fast_transfer import to_numpy,to_tensor


def cis(x, noise=False):
    """Scale the upstream 256/128 boxcar STFT to 40/20 for short WiSig frames."""
    if noise:
        snr = torch.empty(len(x),1,1,device=x.device).uniform_(20,40)
        x = x + torch.randn_like(x)*x.square().mean((1,2),keepdim=True).sqrt()*10**(-snr/20)
    z = torch.complex(x[:,0],x[:,1])
    z = z / z.abs().square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()
    f = torch.fft.fftshift(torch.fft.fft(z.unfold(1,40,20),dim=-1),dim=-1)
    log_power = f[:,:,12:28].abs().square().clamp_min(1e-12).log10()
    return log_power.diff(dim=1).transpose(1,2).unsqueeze(1).contiguous()


class Residual(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1))
        self.skip = nn.Identity() if a==b else nn.Conv2d(a,b,1)

    def forward(self,x):
        return F.relu(self.f(x)+self.skip(x))


class HoRFFI(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1,32,7,2,3),nn.ReLU(),
            Residual(32,32),Residual(32,32),Residual(32,64),Residual(64,64),
            nn.AvgPool2d(2),nn.Flatten())
        self.mu = nn.Linear(64*4*2,512)
        self.logvar = nn.Linear(64*4*2,512)
        self.head = nn.Linear(512,6)

    def forward(self,x,sample=False):
        f = self.encoder(cis(x,noise=sample))
        mu, lv = self.mu(f),self.logvar(f).clamp(-12,8)
        z = mu + torch.randn_like(mu)*torch.exp(.5*lv) if sample else mu
        return F.normalize(z),self.head(z),lv


def clusters(d,min_samples,quantile):
    """DBSCAN on precomputed pairwise distances; use distinct singleton IDs for noise."""
    r = max(1e-8,float(np.quantile(np.partition(d,min_samples-1,axis=1)[:,min_samples-1],quantile)))
    near = d<=r
    core = near.sum(1)>=min_samples
    label = np.full(len(d),-1,dtype=np.int64)
    count = 0
    for i in np.flatnonzero(core):
        if label[i]>=0:
            continue
        label[i] = count
        stack = [i]
        while stack:
            j = stack.pop()
            new = near[j] & (label<0)
            label[new] = count
            stack.extend(np.flatnonzero(new & core))
        count += 1
    noise = label<0
    label[noise] = count+np.arange(noise.sum())
    return label,int(noise.sum()),count


def svib(z,lv,cfg,rng):
    # Pseudo-label generation is detached. Eq. (10) and (17) act on the unperturbed z.
    with torch.no_grad():
        a = rng.beta(cfg['alpha'],cfg['alpha'],size=len(z))
        a[rng.random(len(z))>=cfg['mix_p']] = 1.
        w = to_tensor(a[:,None],z.device,np.float32)
        mixed = w*z+(1-w)*z[torch.randperm(len(z),device=z.device)]
        d = to_numpy(torch.cdist(mixed,mixed),np.float32)
        np.fill_diagonal(d,0.)
        labels,noise,groups = clusters(d,cfg['min_samples'],cfg['radius_quantile'])
        labels = to_tensor(labels,z.device,np.int64)
    i,j = torch.triu_indices(len(z),len(z),1,device=z.device)
    same = (labels[i]==labels[j]).float()
    dist = (z[i]-z[j]).norm(dim=1)
    within = (same*dist.square()).sum()/same.sum().clamp_min(1)
    between = ((1-same)*dist).sum()/(1-same).sum().clamp_min(1)
    separation = F.relu(cfg['margin']-between).square()*(1-same).amax()
    compression = (lv.exp()-lv-1).mean()+within
    return cfg['compression']*compression+cfg['similarity']*separation,noise,groups


def knn(q,bank,k=15):
    """Uniform k-NN with lower class index on vote ties; mean Euclidean distance rejects."""
    n,shots,_ = bank.shape
    dist,index = torch.cdist(q,bank.flatten(0,1)).topk(k,largest=False)
    vote = F.one_hot(index//shots,n).sum(1).argmax(1)
    return vote,dist.mean(1)
