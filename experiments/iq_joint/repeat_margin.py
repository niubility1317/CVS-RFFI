"""Estimate reliable local IQ corrections from repeated source observations."""
import torch
from panel import REPEAT_MARGIN_ARMS as KEYS
from group_margin import PARENT,FOLDS,TERMS,FEATURES,COUNT,describe,edits,render,grouped
import group_margin as group
import reader_transfer as base

CONFIG = dict(zip(KEYS,("shared_rival","repeat_filter","shared_rival_repeat_filter"),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("Single shared calibration group")
    return KEYS


class Recovery(group.Recovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG:
            raise ValueError("Invalid paired transfer method")
        super().__init__("GMR1",backbone,n)
        self.key = key


def competitor(scores,clean):
    if (scores.ndim!=2 or len(scores)!=3900 or clean.shape!=(300,scores.shape[1])
            or not scores.isfinite().all() or not clean.isfinite().all()):
        raise ValueError("Wrong paired source layout")
    # Select the same competitor on both noise realizations of one physical view.
    avg = .5*(scores[:1800]+scores[1800:3600])
    other = torch.cat((avg,avg,scores[3600:]))
    own = clean.argmax(1)
    paired = own.repeat_interleave(6)
    return other.scatter(1,torch.cat((paired,paired,own))[:,None],-torch.inf).argmax(1)


def slopes(data,clean,reader,peer,plain):
    z,basis,context = data
    coeff = torch.zeros(len(z),TERMS,2,device=z.device,requires_grad=True)
    change = (torch.view_as_complex(coeff)[:,:,None]*basis).sum(1)
    logits = reader(render(z,change))
    confidence,own = clean.softmax(1).max(1)
    other = logits.detach().scatter(1,own[:,None],-torch.inf).argmax(1)
    rows = []
    for i,rival in enumerate((other,peer)):
        margin = (logits.gather(1,own[:,None])-logits.gather(1,rival[:,None])).flatten()
        g, = torch.autograd.grad(margin.sum(),coeff,retain_graph=i==0)
        x = (g.flatten(1)[:,:,None]*context[:,None]).flatten(1)
        confidence_ok = confidence*(confidence>=.90)
        m = margin.detach()
        weight = .1+confidence_ok*(.3+torch.exp(-m.abs()/2.))
        target = confidence_ok*(1.-m).clamp(0.,1.5)
        if plain:
            target,weight = torch.zeros_like(m),torch.full_like(m,3.)
        rows.append(torch.cat((x,target[:,None],weight[:,None]),1))
    return torch.stack(rows,1).detach()


def moments(obs,rx,clean):
    if obs.shape!=(3900,2,COUNT+2):
        raise ValueError("Missing alternate challenger response")
    # First two moments are the original RXT0 solve and its shared-rival counterpart.
    blocks = []
    for a in obs.unbind(1):
        original = base.moments(a,rx)
        pair = rx.repeat_interleave(6)
        x,y = a[:1800,:COUNT].double(),a[1800:3600,:COUNT].double()
        matrices = []
        for j in range(FOLDS):
            u,v = x[pair==j],y[pair==j]
            cross = u.T@v
            matrices.append(torch.stack((u.T@u+v.T@v,cross+cross.T)))
        # Pad target dimension only to allow addition of shard summaries.
        blocks.append(torch.cat((original[:,None],torch.nn.functional.pad(torch.stack(matrices),(0,1,0,1))),1))
    return torch.stack(blocks),rx.bincount()*13


def shrink(energy,cross,w,n):
    # Generalized eigenmodes of cross relative to within-draw energy plus regularization.
    ridge = .04*energy.diagonal()+.002*n
    chol = torch.linalg.cholesky(energy+torch.diag(ridge))
    v = torch.linalg.solve_triangular(chol,cross,upper=False)
    white = torch.linalg.solve_triangular(chol,v.T,upper=False)
    rho,vec = torch.linalg.eigh(.5*(white+white.T))
    # Return to primal coefficient coordinates after attenuating low-repeatability modes.
    projected = vec.T@(chol.T@w)
    kept = vec@(rho.clamp(0.,1.)*projected)
    out = torch.linalg.solve_triangular(chol.T,kept[:,None],upper=True).flatten()
    return out,torch.stack((rho.min(),rho.mean(),rho.max(),(rho>0).double().mean(),out.norm(),w.norm()))


def solve(total,counts,key):
    if (key not in KEYS or total.shape!=(2,FOLDS,3,COUNT+1,COUNT+1) or counts.shape!=(5,)
            or counts.min()<=0 or counts.min()!=counts.max()):
        raise ValueError("Invalid paired calibration")
    gram = total[int(key!=KEYS[1])]
    answer = base.solve(gram[:,0],int(counts.sum()))
    reports,final = [],[]
    for f in range(FOLDS):
        included = torch.arange(FOLDS,device=gram.device)!=f
        energy,cross = gram[included,1:,:-1,:-1].sum(0)
        w = answer[f].flatten().double()
        if key==KEYS[0]:
            filtered = w
            stats = torch.stack((w.new_zeros(()),)*4+(w.norm(),w.norm()))
        else:
            filtered,stats = shrink(energy,cross,w,int(counts[included].sum()))
        reports.append(stats)
        final.append(filtered.reshape(TERMS*2,FEATURES))
    result = torch.stack(final).float()
    history = torch.stack(reports)
    if not result.isfinite().all() or not history.isfinite().all():
        raise FloatingPointError("Invalid paired solve")
    return result,history
