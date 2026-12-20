"""Single-IQ conditional rescue and damage probabilities on frozen actions."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from direct_paired import project
import action_control as old
from value_fit import correction,detail
from panel import EVENT_DIRECTION_ARMS as ARMS

RULES=("signed","activity","conditional","transitions","soft_transitions","joint",
       "contrast","noise","wave","sequence","tf","pa","response","all_branches",
       "retain","innovate","protect","adaptive","long_noise","long_protect")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "AXC"+str(ARMS.index(key)//N*N+7)


def config(key):
    i=ARMS.index(key)%N
    return dict(rule=RULES[i],scalar=i==0,activity=i in (1,2) or i>=5,conditional=i>=2,
                transitions=i>=3,smooth_events=i>=4,contrast=i>=6,noise_target=i>=7,
                waveform=8<=i<=17 or i==19,
                protect_branch=0 if i<9 or i==18 else min(5,i-8),
                preserve_prior=i in (14,16,17,19),innovation=i in (15,16,17,19),
                adaptive=i==17,draws=8 if i>=18 else 4)


def combine(cfg,base,activity,signed,events):
    """All inputs are predictions. Event order is rescue given miss, damage given hit."""
    if cfg["scalar"]:
        return signed.squeeze(-1)
    if cfg["activity"]:
        direction=(signed.squeeze(-1) if not cfg["conditional"] else
                   (1.-base)*signed[:,:,0]+base*signed[:,:,1])
        direction=activity*direction
        if not cfg["transitions"]:
            return direction
    change=(1.-base)*events[:,:,0]-base*events[:,:,1]
    reward=.3*torch.tanh(12.*change)
    return .5*(direction+reward) if cfg["activity"] else reward


def features_for_innovation(a,f):
    u=f[3][:,0]
    taps=torch.stack([F.pad(u[:,k:],(0,k)) if k>0 else F.pad(u[:,:k],(-k,0))
                      for k in (-4,-1,1,4)],1)
    return torch.cat((f[4],taps),1),torch.fft.fft(u,norm="ortho")


def synthesis(a,basis,coeff):
    """Local complex detail/FIR edit plus a packet-specific spectral multiplier."""
    tiles,spectrum=basis
    controls=F.interpolate(coeff.tanh(),size=a.size(-1),mode="linear",align_corners=False)
    real,imag=controls.chunk(2,1)
    weights=torch.complex(real,imag)
    local=(weights[:,:7]*tiles).sum(1)
    spectral=torch.fft.ifft(weights[:,7]*spectrum,norm="ortho")
    return .003*old.rms(a)*project(a,(local+spectral)[:,None])[:,0]


class Events(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=old.Encoder(68)
        self.high=nn.Sequential(nn.Conv1d(18,48,7,4,3),nn.SiLU(),
                                nn.Conv1d(48,64,5,4,2),nn.SiLU())
        self.kind=nn.Parameter(torch.randn(3,16)*.1)
        self.merge=nn.Sequential(nn.Conv1d(272,96,1),nn.SiLU(),
                                 nn.Conv1d(96,64,3,padding=1),nn.SiLU())
        self.attend=nn.Conv1d(64,1,1)
        self.context=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.SiLU())
        self.baseline=nn.Linear(128,1)
        self.single=nn.Linear(64,1)
        self.strength=nn.Linear(64,1)
        self.sign=nn.Linear(64,2)
        self.flip=nn.Linear(64,2)
        nn.init.constant_(self.flip.bias,-5.)
        self.local=nn.Conv1d(128,4,1)
        self.extra=nn.Sequential(nn.Conv1d(128,64,3,padding=1),nn.SiLU(),nn.Conv1d(64,16,1))
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def specialize(self,i):
        self.cfg=cfg=config(ARMS[i])
        if i>=2:
            self.single=None
        if not cfg["activity"]:
            self.strength=None
        if not cfg["activity"] or not cfg["conditional"]:
            self.sign=None
        if not cfg["conditional"]:
            self.baseline=None
        if not cfg["transitions"]:
            self.flip=None
        if not cfg["noise_target"]:
            self.local=None
        if not cfg["innovation"]:
            self.extra=None
        return self

    def estimate(self,a,f,obs):
        extra,prior,time,freq,basis=obs
        h=self.encode(f,extra)
        common=h[:,None].expand(-1,3,-1,-1).flatten(0,1)
        fine=self.high(torch.cat((time,freq),2).flatten(0,1)).view(len(a),3,64,16)
        contrast=fine-fine.mean(1,True)
        kind=self.kind[None,:,:,None].expand(len(a),-1,-1,16).flatten(0,1)
        rep=self.merge(torch.cat((common,fine.flatten(0,1),contrast.flatten(0,1),kind),1))
        pool=(rep*self.attend(rep).softmax(2)).sum(2).view(len(a),3,64)
        z=self.context(torch.cat((pool,pool-pool.mean(1,True)),2))
        base=None if self.baseline is None else self.baseline(h.mean(2))
        active=None if self.strength is None else self.strength(z).squeeze(-1)
        flip=None if self.flip is None else self.flip(z)
        direction=(self.single(z) if self.single is not None else
                   self.sign(z) if self.sign is not None else None)
        score=combine(self.cfg,None if base is None else base.sigmoid(),
                      None if active is None else active.sigmoid(),
                      None if direction is None else direction.tanh(),
                      None if flip is None else flip.sigmoid())
        local=None if self.local is None else self.local(h)
        delta=0.
        if self.extra is not None:
            delta=synthesis(a,basis,self.extra(h.detach()))
            if self.cfg["adaptive"]:
                delta=delta*(1.-.9*base.detach().sigmoid())
        return score,base,active,direction,flip,local,delta

    def forward(self,a,f,parts,obs):
        score,*_,delta=self.estimate(a,f,obs)
        w=correction(obs[1],score)
        return old.mix(parts,w)+delta,w


class Recovery(old.Recovery):
    def __init__(self,key,n,source=None):
        nn.Module.__init__(self)
        self.key=key
        prev=old.Recovery(origin(key),n) if source is None else source
        self.parent,self.field,self.bank,self.anchor=prev.parent,prev.field,prev.bank,prev.heads[7]
        self.eval().requires_grad_(False)
        template=Events()
        self.heads=nn.ModuleList([copy.deepcopy(template).specialize(i) for i in range(N)])

    @torch.no_grad()
    def observe(self,a,d,f,cfg=None):
        parts=self.bank(a,d,f)
        prior=self.anchor.predict(a,f,parts)[0]
        basis=features_for_innovation(a,f) if cfg is None or cfg["innovation"] else None
        return parts,(old.action_features(a,parts),prior,*detail(f,a,parts),basis)

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        d,f=self.inputs(y,a)
        parts,obs=self.observe(a,d,f)
        out=[head(a,f,parts,obs) for head in self.heads]
        return a,torch.stack([a+v[0] for v in out],1),torch.stack([v[1] for v in out],1)

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,f=self.inputs(y,a)
        head=self.heads[ARMS.index(self.key)%N]
        parts,obs=self.observe(a,d,f,head.cfg)
        return a+head(a,f,parts,obs)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
