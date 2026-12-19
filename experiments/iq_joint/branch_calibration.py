"""Packet-local scale controls for frozen noise and reference value estimates."""
import torch
import noise_rotation as rot
import packet_diversity as pdv
from panel import BRANCH_CALIBRATION_ARMS as ARMS

RULES=("replay_base","replay_risk","scaled_replay","scaled_cross",
       "scaled_fusion","agreement","relative","lower_fusion")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+8]


def mapping(key):
    g,j=divmod(ARMS.index(key),8)
    return rot.ARMS[8*g],RULES[j]


def normalize(x):
    # One scale across folds and alternatives for each packet, with no batch reduction.
    size=x.square().mean((0,2),keepdim=True).sqrt()
    return x/size.clamp_min(1.e-8)


def select(q,ref,rule):
    new,risk,blend,old,stable=q.unbind(-1)
    ids=ref.new_tensor([0,*pdv.prior.TIME])
    def grid(x):
        return x.scatter(2,ref[None,:,None].expand(len(x),-1,1),0.).index_select(2,ids)
    def lower(x):
        return x.mean(0)-x.std(0,unbiased=False)
    def decide(value):
        best,index=value.max(1)
        return torch.where(best>0.,ids[index],ref)

    if rule=="replay_base":
        return decide(lower(grid(.5*(new+stable))))
    if rule=="replay_risk":
        return decide(lower(grid(.5*(old+risk))))
    if rule=="scaled_replay":
        return decide(lower(normalize(grid(new))+normalize(grid(risk))))
    if rule=="scaled_cross":
        return decide(lower(normalize(grid(new))+normalize(grid(stable))))

    baseline=.5*(old+stable)
    left=normalize(grid(baseline))
    right=normalize(grid(blend))
    if rule=="scaled_fusion":
        return decide(lower(left+right))
    if rule=="agreement":
        return decide(torch.minimum(lower(left),lower(right)))
    if rule=="lower_fusion":
        return decide(lower(left)+lower(right))
    if rule!="relative":
        raise ValueError("Unknown fusion rule")
    # Keep the original PDV4 choice unless the mean relative change survives fold uncertainty.
    start=decide(lower(grid(baseline)))
    joint=left+right
    keep=torch.where(start[:,None]==ids[None],1.,0.)
    current=(joint*keep[None]).sum(2,True)
    changes=torch.cat((joint-current,-current),2)
    improvement,which=lower(changes).max(1)
    next_id=torch.where(which==len(ids),ref,ids[which.clamp_max(len(ids)-1)])
    return torch.where(improvement>0.,next_id,start)


def choose(key,z,options,values):
    atoms,w,ref=options
    pick=select(values,ref,mapping(key)[1])
    weights=w[torch.arange(len(z),device=z.device),pick]
    return z+(weights[:,:,None]*atoms).sum(1),weights


class Recovery(rot.Recovery):
    def __init__(self,key,n):
        super().__init__(mapping(key)[0],n)
        self.key=key
        self.fixed=pdv.StatusNet()

    def value(self,ctx,ref):
        template,_=mapping(self.key)
        active=rot.config(template)["population"]
        r=rot.scores(self.head(ctx,ref),ref,population=active)
        old=pdv.scores(self.fixed(ctx,ref),ref)
        return torch.stack((r[...,0],r[...,2],r[...,1],old[...,0],old[...,2]),3)

    @torch.no_grad()
    def proposals(self,y):
        z,options,ctx=self.prepare(y)
        return z,options,self.value(ctx,options[2])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
