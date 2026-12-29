"""Same-device and strongest wrong-device supervision on disjoint training domains."""
import torch
from torch.nn import functional as F

MODES=('realband','vband','crossce','crossband')


def directional(real,virtual,mode):
    # One reference and one probe domain; identity weights do not depend on probe counts.
    r=F.normalize(real[0,:,:5].mean(1),dim=1)
    v=F.normalize(virtual[0].mean(1),dim=1) if virtual is not None else None
    crossed=mode in ('crossce','crossband')
    def side(probes,own,other):
        centers=torch.cat([own,other]) if crossed else own
        s=probes@centers.T
        labels=torch.arange(4,device=s.device)
        positive=s[labels,:,labels]
        impostor=s.masked_fill(labels[:,None,None]==torch.arange(len(centers),device=s.device),-torch.inf).amax(-1)
        ce=F.cross_entropy((s*12.).flatten(0,1),labels.repeat_interleave(s.shape[1]))
        band=.5*(F.softplus(12*(.80-positive))+F.softplus(12*(impostor-.65))).mean()
        summary=torch.stack((positive.mean(),impostor.mean(),
                             ((positive>=.80)&(impostor<.65)).float().mean())).detach()
        return band,ce,summary
    real_loss,real_ce,stats=side(real[1],r,v)
    if v is None:
        return .125*real_loss,stats
    virtual_loss,virtual_ce,_=side(virtual[1],v,r)
    if mode=='crossce':
        return .25*.5*(real_ce+virtual_ce),stats
    return .25*virtual_ce+.125*.5*(real_loss+virtual_loss),stats


def penalty(real,virtual,mode):
    if mode not in MODES or (virtual is None)!=(mode=='realband'):
        raise ValueError('Inconsistent paired directions')
    real=F.normalize(real,dim=-1).reshape(2,4,-1,160)
    if real.shape[2]<5:
        raise ValueError('Need five training references per device')
    if virtual is not None:
        virtual=F.normalize(virtual,dim=-1).reshape(2,4,3,160)
    a,x=directional(real,virtual,mode)
    b,y=directional(real.flip(0),None if virtual is None else virtual.flip(0),mode)
    loss=.5*(a+b)
    return loss,torch.cat((loss.detach().reshape(1),.5*(x+y)))


DUAL = ('blend','late','early','bridge')


def combine(training,inference,n,mode,epoch):
    """Same records in two forward modes. Both views share the same encoder and optimizer."""
    if mode not in DUAL or not 0<=epoch<20 or training.shape!=inference.shape or len(training)!=n+24:
        raise ValueError('Invalid mixed geometry task')
    if mode=='bridge':
        def split(z):
            return (F.normalize(z[:n],dim=-1).reshape(2,4,-1,160),
                    F.normalize(z[n:],dim=-1).reshape(2,4,3,160))
        r0,v0=split(training)
        r1,v1=split(inference)
        values=[]
        for i in (0,1):
            for ra,rb,va,vb in ((r0,r1,v0,v1),(r1,r0,v1,v0)):
                values.append(directional(torch.stack((ra[i],rb[1-i])),
                                          torch.stack((va[i],vb[1-i])),'crossce'))
        loss=sum(v[0] for v in values)/4
        return loss,torch.cat([loss.detach().reshape(1),torch.stack([v[1] for v in values]).mean(0)])
    a,x=penalty(training[:n],training[n:],'crossce')
    b,y=penalty(inference[:n],inference[n:],'crossce')
    w={'blend':.5,'late':epoch/19.,'early':1.-epoch/19.}[mode]
    return (1-w)*a+w*b,(1-w)*x+w*y
