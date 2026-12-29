"""Distill aligned clean packet embeddings or gallery scores from the unmodified E50."""
import torch
from torch.nn import functional as F

from . import boundary
from .protection import REFERENCE_SEED
from .source import require
from .synthetic import synthesize, schedule

# score-real, score-virtual, point-real, point-virtual
WEIGHTS={"tpair":[0.005,0.005,0,0],"tnear":[0.005,0.005,0,0],"tperm":[0.005,0.005,0,0],"treal":[0.005,0,0,0],"tvirt":[0,0.005,0,0],"tpoint":[0,0,0.05,0.05],"tweak":[0.001,0.001,0,0],"tjoint":[0.0025,0.0025,0.025,0.025]}
ROWS=list(WEIGHTS)
COLUMNS=['genuine','rival','unique','pull','repel','real_score','virtual_score',
         'real_point','virtual_point','weighted_loss']


def reorder(z,mode):
    if mode not in ('tnear','tperm'):
        return z
    probes=z[30:].reshape(2,6,160)
    # Keep scene, RX, packet count and role set unchanged. Only change teacher assignment.
    changed=probes.flip(0) if mode=='tnear' else probes.roll(1,1)
    return torch.cat((z[:30],changed.flatten(0,1)))


def pack_virtual(bank,plan):
    a,b,s,k,u=plan
    ref=bank[int(a),k.tolist(),:5].flatten(0,1)
    return torch.cat((ref,bank[int(b),k.tolist()+u.tolist(),5+int(s)]))


def real_reference(z):
    require(z.shape==(6300,160) and not z.requires_grad,'Expected frozen E50 labeled bank')
    ordered=z.reshape(15,6,70,160)
    return torch.stack([ordered[:,:,ix.tolist()].reshape(15,6,2,5,160)
                        for ix in boundary.slots()])


class CleanEpisodes:
    def __init__(self,mode,source,reader,extract,clean):
        self.mode=mode
        self.base=boundary.BoundaryEpisodes('brepel',source)
        self.labeled=real_reference(clean)
        self.plan=schedule(REFERENCE_SEED,111)
        if mode!='treal':
            noisy,original=synthesize(REFERENCE_SEED,'blend',True,return_clean=True)
            require(not reader.training and not any(p.requires_grad for p in reader.parameters()),
                    'Expected original frozen E50 teacher')
            z,_=extract(reader,original.reshape(-1,2,256))
            self.teacher=z.reshape(6,36,11,160)
            self.samples=torch.utils.dlpack.from_dlpack(noisy).cuda()

    def batch(self,i):
        iq=self.base.batch(i)
        clean=boundary.pack(self.labeled,self.base.plan[i])
        if self.mode=='treal':
            return iq,clean
        plan=self.plan[i]
        target=reorder(pack_virtual(self.teacher,plan),self.mode)
        return torch.cat((iq,pack_virtual(self.samples,plan))),torch.cat((clean,target))


def geometry(z):
    z=F.normalize(z,dim=-1)
    support=F.normalize(z[:30].reshape(6,5,z.shape[-1]).mean(1),dim=-1)
    return z[30:]@support.T


def imitate(z,teacher,virtual=False):
    # Synthetic supports already are clean. Compare only their query packets for point loss.
    start=30 if virtual else 0
    point=(1.-F.cosine_similarity(z[start:],teacher[start:],dim=1)).mean()
    matrix=40.*F.smooth_l1_loss(geometry(z),geometry(teacher),beta=.02)
    return matrix,point


def loss(z,teacher,mode,tau):
    require(z.shape==teacher.shape==((48 if mode=='treal' else 90),160) and
            not teacher.requires_grad,'Original same-packet reference required')
    g,b=boundary.scores(z[:48])
    pull=F.softplus(boundary.SLOPE*(tau-g)).mean()
    repel=F.softplus(boundary.SLOPE*(b-tau)).mean()
    unique=((g>=tau)&(b<tau)).float().mean()
    sr,pr=imitate(z[:48],teacher[:48])
    sv=pv=z.new_zeros(())
    if mode!='treal':
        sv,pv=imitate(z[48:],teacher[48:],virtual=True)
    total=.005*pull+.015*repel+sum(w*t for w,t in zip(WEIGHTS[mode],(sr,sv,pr,pv)) if w)
    return total,torch.stack([g.mean(),b.mean(),unique,pull,repel,sr,sv,pr,pv,total]).detach()
