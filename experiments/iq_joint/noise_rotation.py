"""Low-elevation or global same-channel noise resampling and common-action prediction."""
import torch
import packet_diversity as base
from packet_diversity import anchor,StatusNet,N,prior
from panel import NOISE_ROTATION_ARMS as ARMS

RULES=(*base.RULES[:5],"common_time","twins_fixed","twins_matched")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,j=divmod(ARMS.index(key),8)
    return dict(branches=7,noise=True,twins=True,protect=True,
                anchor_features=False,anchor_pairs=True,alignment=False,rotate=False,
                all_scenes=bool(g%2),population=g>=2,rule=RULES[j])


def scores(out,ref,*,population=False):
    raw=anchor.scores(out,ref,population=population)
    _,common,diff=prior.utilities(out[0],ref,population=population).unbind(-1)
    return torch.cat((raw,common[...,None],diff[...,None]),3)


def select(q,ref,rule):
    if rule in RULES[:5]:
        return base.select(q[...,:5],ref,rule)
    _,_,fixed,_,common,diff=q.unbind(-1)
    value=common if rule=="common_time" else .5*(common+diff+fixed)
    value=value.scatter(2,ref[None,:,None].expand(len(value),-1,1),0.)
    choices=[0,*prior.TIME]
    if rule=="twins_matched":
        choices.extend(range(prior.joint.N,N))
    ids=ref.new_tensor(choices)
    lower=value.mean(0)-value.std(0,unbiased=False)
    best,idx=lower.index_select(1,ids).max(1)
    return torch.where(best>0,ids[idx],ref)


def choose(key,z,options,values):
    atoms,w,ref=options
    pick=select(values,ref,config(key)["rule"])
    weights=w[torch.arange(len(z),device=z.device),pick]
    return z+(weights[:,:,None]*atoms).sum(1),weights


class Recovery(base.Recovery):
    def __init__(self,key,n):
        super().__init__(base.ARMS[0],n)
        first(key)
        self.key=key

    @torch.no_grad()
    def proposals(self,y):
        z,opt,ctx=self.prepare(y)
        return z,opt,scores(self.head(ctx,opt[2]),opt[2],population=config(self.key)["population"])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
