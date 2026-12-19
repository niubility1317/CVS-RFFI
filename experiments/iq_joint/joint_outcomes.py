"""Joint support over the outcomes of six edits against the same retained packet."""
import math
import torch
from torch import nn
import packet_diversity as pdv
import raw_return as raw
from margin_transfer import STATE,LOCAL,N,FOLDS
from risk_field import FoldLinear
from panel import JOINT_OUTCOME_ARMS as ARMS

LIMIT=2**N-1
BOOST=12.


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    i,j=divmod(ARMS.index(key),4)
    return dict(pairwise=bool(i&1),reversal=bool(i&2),rank=16,rule=raw.RULES[j])


def support():
    # With a shared binary baseline, a packet can contain fixes or harms, never both.
    codes=torch.arange(1,LIMIT+1)[:,None]
    bits=((codes>>torch.arange(N))&1).float()
    states=torch.cat((torch.zeros(1,N),bits,-bits))
    levels=torch.cat((torch.zeros(len(states),1),states),1)
    wins=(levels[:,:,None]>levels[:,None,:]).float()
    i,j=torch.triu_indices(N,N,offset=1)
    return bits,bits[:,i]*bits[:,j],wins.flatten(1)


def posterior(status):
    scale=status.new_tensor([0.,math.log(BOOST),math.log(BOOST),math.log(BOOST)])
    return (status-scale).softmax(-1)


class Response(nn.Module):
    """One distribution over 127 outcomes per fold, including an unchanged outcome."""
    def __init__(self):
        super().__init__()
        self.packet=nn.Sequential(FoldLinear(STATE,192),nn.SiLU(),FoldLinear(192,128))
        self.edit=FoldLinear(LOCAL,128)
        self.noise=FoldLinear(128,16)
        self.down=FoldLinear(128,16)
        self.up=FoldLinear(16,128)
        self.effects=nn.Sequential(FoldLinear(384,96),nn.SiLU(),FoldLinear(96,5))
        self.shared=nn.Sequential(FoldLinear(256,96),nn.SiLU(),FoldLinear(96,4+N*(N-1)))
        for name,value in zip(("bits","both","wins"),support(),strict=True):
            self.register_buffer(name,value,persistent=False)

    def forward(self,x,d,*,auxiliary=None):
        h=self.packet(x[None].expand(FOLDS,-1,-1))
        v=self.edit(d.flatten(0,1)[None].expand(FOLDS,-1,-1))
        # Predict local log noise-to-signal ratios from the input only.
        noise=self.noise(h)
        rank=self.down(v).reshape(FOLDS,len(x),N,16)
        adjustment=self.up((rank*noise.tanh()[:,:,None]).flatten(1,2))
        e=(v+adjustment).reshape(FOLDS,len(x),N,128)
        context=h[:,:,None].expand_as(e)
        joint=torch.cat((context,e,context*e),3)
        hidden=self.effects[1](self.effects[0](joint.flatten(1,2)))
        local=self.effects[2](hidden).reshape(FOLDS,len(x),N,5)
        shared=self.shared(torch.cat((h,e.mean(2)),2))
        status=shared[:,:,:4]
        pair=shared[:,:,4:].reshape(FOLDS,len(x),2,-1)
        # Singleton and pair potentials score the whole changed set, with all-harm separate.
        z=local[...,:2].transpose(2,3)@self.bits.T+pair@self.both.T
        gains=z[:,:,0].log_softmax(-1)
        harms=z[:,:,1,:-1].log_softmax(-1)
        prob=posterior(status)
        sets=torch.cat((prob[:,:,:1],prob[:,:,1:2]*gains.exp(),
                        prob[:,:,2:3]*harms.exp(),prob[:,:,3:4]),2)
        wins=(sets@self.wins).reshape(FOLDS,len(x),N+1,N+1)
        out=status,gains,harms,local[...,2:].tanh(),noise,wins
        if auxiliary is None:
            return out
        return out,auxiliary(hidden).reshape(FOLDS,len(x),N,-1).tanh()


def prediction(output,cfg):
    status,*_,wins=output
    prob=posterior(status)
    fix,harm=wins[:,:,1:,0],wins[:,:,0,1:]
    return torch.stack((fix-harm,harm,prob[:,:,1:2].expand_as(fix),prob[:,:,3:4].expand_as(fix)),3)


def select(key,scores):
    return raw.select(raw.ARMS[ARMS.index(key)%4],scores)


def choose(key,a,waves,scores):
    return raw.choose(raw.ARMS[ARMS.index(key)%4],a,waves,scores)


class Recovery(raw.Recovery):
    def __init__(self,key,n):
        nn.Module.__init__(self)
        first(key)
        self.key=key
        self.parent=pdv.Recovery("PDV4",n)
        self.risk=Response()

    @torch.no_grad()
    def proposals(self,y):
        a,waves,x,d=self.observe(y)
        return a,waves,prediction(self.risk(x,d),config(self.key))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
