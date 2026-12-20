"""Compare the same action across physical packets and calibrate on separate source IQ."""
import copy
import torch
from torch import nn
import action_control as old
import event_replay as previous
from event_replay import paths,describe,GRID,ACTIONS,edge
from panel import PATH_CONTRAST_ARMS as ARMS

RULES=("uniform","scene_matched","event","within_path","within_scene","targeted",
       "noise","impact","transition","joint","long_joint","cal_event","cal_scene",
       "cal_targeted","cal_noise","cal_impact","cal_transition","cal_joint",
       "cal_long","cal_guard")
N=len(RULES)
FIT=11
BASE=(*range(FIT),2,4,5,6,7,8,9,10,10)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "AXC"+str(ARMS.index(key)//N*N+7)


def config(key):
    i=ARMS.index(key)%N
    j=BASE[i]
    mode="uniform" if j==0 else "scene" if j==1 else "event" if j<=4 else "targeted"
    return dict(rule=RULES[i],source_index=j,limit=ACTIONS,pairwise=True,replay=mode,
                noise_order=j>=6,noise_target=j>=6,across=j>=3,matched=j>=4,
                impact=j in (7,9,10),transition=j>=8,calibrated=i>=FIT,
                guard=.10 if i==19 else 0.,threshold=.03,draws=8 if j==10 else 4)


def select_index(score,cfg):
    if cfg["calibrated"]:
        return score.argmax(1)
    return previous.select_index(score,cfg)


def read_scores(score,signals,cfg,calibration):
    if not cfg["calibrated"]:
        return score
    # Parameters are fixed before test inference. No cross-packet normalization.
    x=(signals-calibration[0])/calibration[1]
    prob=(x*calibration[2]+calibration[3]).sigmoid()
    flip,positive=prob.unbind(-1)
    benefit=flip*(2.*positive-1.-cfg["guard"])
    return torch.cat((torch.zeros_like(benefit[:,:1]),benefit),1)


class Utility(previous.Utility):
    def __init__(self):
        super().__init__()
        self.structure=nn.Linear(64,6)
        self.register_buffer("calibration",torch.zeros(4,ACTIONS-1,2))
        self.calibration[1].fill_(1.)

    def specialize(self,i):
        self.cfg=cfg=config(ARMS[i])
        if not (cfg["transition"] or cfg["impact"]):
            self.structure=None
        if not cfg["noise_target"]:
            self.noise=None
        return self

    def signals(self,obs):
        score,aux,noise=super().forward(obs)
        if self.cfg["transition"]:
            evidence=aux[:,1:,:2]
        else:
            evidence=torch.stack((score[:,1:].abs(),score[:,1:]),-1)
        impact=None if not self.cfg["impact"] else aux[:,:,2:]
        return score,evidence,impact,noise

    def forward(self,obs):
        score,evidence,_,_=self.signals(obs)
        return read_scores(score,evidence,self.cfg,self.calibration),score,evidence

    def decide(self,obs):
        score=self(obs)[0]
        if not score.isfinite().all():
            raise FloatingPointError("Nonfinite calibrated utility")
        return select_index(score,self.cfg)+1


class Recovery(old.Recovery):
    def __init__(self,key,n,source=None):
        nn.Module.__init__(self)
        self.key=key
        prev=old.Recovery(origin(key),n) if source is None else source
        self.parent,self.field,self.bank,self.anchor=prev.parent,prev.field,prev.bank,prev.heads[7]
        self.eval().requires_grad_(False)
        template=Utility()
        self.heads=nn.ModuleList([copy.deepcopy(template).specialize(i) for i in range(N)])

    @torch.no_grad()
    def observe(self,y,a):
        d,f=self.inputs(y,a)
        parts=self.bank(a,d,f)
        prior=self.anchor.predict(a,f,parts)[0]
        waves=paths(a,old.mix(parts,prior),f[3][:,1])
        return waves,describe(waves,f[0],f[1])

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        waves,obs=self.observe(y,a)
        # All calibrated variants are exact copies of their base head, except
        # for the frozen source-only calibration buffers.
        raw=[head.signals(obs)[:2] for head in self.heads[:FIT]]
        scores=[read_scores(*raw[head.cfg["source_index"]],head.cfg,head.calibration)
                for head in self.heads]
        if not torch.stack(scores).isfinite().all():
            raise FloatingPointError("Invalid utility")
        decisions=torch.stack([select_index(s,h.cfg)+1
                               for s,h in zip(scores,self.heads,strict=True)],1)
        return a,waves,decisions

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        waves,obs=self.observe(y,a)
        idx=self.heads[ARMS.index(self.key)%N].decide(obs)-1
        return waves[torch.arange(len(a),device=a.device),idx]


def select(key,weights):
    return weights[:,ARMS.index(key)%N]


def choose(key,a,waves,weights):
    idx=select(key,weights)
    return waves[torch.arange(len(a),device=a.device),idx-1],idx[:,None].float()
