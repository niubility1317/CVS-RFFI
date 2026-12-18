"""Keep the channel budget fixed while increasing the number of source waveforms."""
import torch
from torch.nn import functional as F
import anchor_state as anchor
from anchor_state import StatusNet, prior, FOLDS, N
from panel import PACKET_DIVERSITY_ARMS as ARMS

RULES=("base_time","blend_time","constant_time","status_time",
       "base_fixed","rank_fixed","fixed_matched","fixed_all")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,j=divmod(ARMS.index(key),8)
    return dict(branches=7,noise=True,twins=True,protect=True,
                anchor_features=False,anchor_pairs=True,
                rotate=bool(g%2),alignment=g>=2,rule=RULES[j])


def relative(values,ref):
    # Normalize across alternatives of one packet, never across packets/receivers.
    center=values[:,torch.arange(len(ref),device=ref.device),ref]
    return F.normalize(values-center[:,:,None],dim=2,eps=1.e-5)


def directions(core,ref):
    # Margin, joint representation, sequence_pool and effective PA residual.
    return relative(core[0][...,[4,5,6,8]].tanh(),ref)


def objective(out,obs,stable,ref,rx,clean,proposals,weights,cfg):
    loss,stats=anchor.objective(out,obs,stable,ref,rx,clean,proposals,weights,cfg)
    truth=relative(obs[None,:,:,[1,2,3,5]],ref)
    predicted=directions(out[0],ref)
    allowed=torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]
    valid=allowed[:,:,None]&(truth.square().sum(2)>.99)
    gap=1.-(truth*predicted).sum(2)
    angular=(gap*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
    total=loss+.5*cfg["alignment"]*angular.sum()
    stats[0]=total.detach()/FOLDS
    return total,torch.cat((stats,angular.detach().mean().view(1)))


def scores(out,ref):
    original=anchor.scores(out,ref)
    rank=directions(out[0],ref).mean(-1)
    return torch.cat((original,rank[:,:,:,None]),3)


def select(q,ref,rule):
    base,blend,fixed,status,rank=q.unbind(-1)
    # A bounded, positive multiplier permits reordering without flipping a sign.
    tilted=fixed*(1.+.5*(rank*N**.5).tanh())
    raw={"base_time":base,"blend_time":blend,"constant_time":fixed,
         "status_time":status,"base_fixed":.5*(base+fixed),"rank_fixed":tilted,
         "fixed_matched":fixed,"fixed_all":fixed}[rule]
    raw=raw.scatter(2,ref[None,:,None].expand(len(raw),-1,1),0.)
    choices=[0,*prior.TIME]
    if rule=="fixed_matched":
        choices.extend(range(prior.joint.N,N))
    elif rule=="fixed_all":
        choices=list(range(N))
    ids=ref.new_tensor(choices)
    value=raw.mean(0)-raw.std(0,unbiased=False)
    best,index=value.index_select(1,ids).max(1)
    return torch.where(best>0,ids[index],ref)


def choose(key,z,options,values):
    atoms,w,ref=options
    pick=select(values,ref,config(key)["rule"])
    weights=w[torch.arange(len(z),device=z.device),pick]
    return z+(weights[:,:,None]*atoms).sum(1),weights


class Recovery(anchor.Recovery):
    def __init__(self,key,n):
        super().__init__(anchor.ARMS[0],n)
        first(key)
        self.key=key

    @torch.no_grad()
    def proposals(self,y):
        z,opt,ctx=self.prepare(y)
        return z,opt,scores(self.head(ctx,opt[2]),opt[2])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
