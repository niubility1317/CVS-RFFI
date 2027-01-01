"""Protect angular separation on measured L without imposing teacher decisions on a proxy."""
import torch
from torch.nn import functional as F

from .source import require

BASE='sOnly'
PLANS={"space18":[0.018,0],"space54":[0.054,0],"space162":[0.162,0],"axis18":[0,0.18],"axis54":[0,0.54],"axis162":[0,1.62],"both18":[0.018,0.18],"both54":[0.054,0.54]}
COLUMNS=['parent_member','current_member','parent_rival_distance','current_rival_distance',
         'smaller_fraction','space_shortfall','direction_shift','geometry_cost']


def similarities(z):
    ref=F.normalize(z[:30].reshape(6,5,160).mean(1),dim=-1)
    return z[30:].reshape(6,3,160) @ ref.T


def objective(features,parent,plan):
    require(plan in PLANS.values() and features.shape==parent.shape==(48,160)
            and not parent.requires_grad, 'Expected an immutable teacher and measured support/query pairs')
    student=F.normalize(features,dim=1)
    fixed=F.normalize(parent,dim=1)
    old=similarities(fixed)
    new=similarities(student)
    i=torch.arange(6,device=features.device)
    # Repeated row identities make all 18*5 off-diagonal pairs physical nonmatches.
    rivals=(i[:,None]+i[:5]+1)%6
    rivals=rivals[:,None,:].expand(6,3,5)
    baseline=1.-old.gather(2,rivals)
    distance=1.-new.gather(2,rivals)
    # Penalize the disappearance of more than a quarter of teacher separation.
    gap=.75*baseline-distance
    protect=80*F.relu(gap).mean()
    # Keep the orientation of each individual unit vector in the original embedding basis.
    direction=.5*(student-fixed).square().sum(1).mean()
    cost=plan[0]*protect+plan[1]*direction
    stats=torch.stack([old.diagonal(dim1=0,dim2=2).mean(),new.diagonal(dim1=0,dim2=2).mean(),
                       baseline.mean(),distance.mean(),(gap>0).float().mean(),protect,direction,cost])
    return cost,stats.detach()


class Teacher:
    def __init__(self,reader,plan):
        require(plan in PLANS.values() and reader is not None and not reader.training
                and not any(p.requires_grad for p in reader.parameters()),'Frozen E50 required')
        self.reader=reader
        self.plan=plan

    def loss(self,iq,features):
        require(iq.shape==(48,2,256) and not self.reader.training,'L support and probes only')
        with torch.no_grad():
            parent=self.reader.features(iq)
        return objective(features,parent,self.plan)
