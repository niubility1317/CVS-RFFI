"""Distributionally robust quadratic margin regression, relative to leaving BTL1 alone."""
import torch
import reader_transfer as base
from reader_transfer import PARENT,FOLDS,FEATURES,TERMS,COUNT,describe,slope,render,combine
from panel import GROUP_MARGIN_ARMS as KEYS

CONFIG = dict(zip(KEYS,("receiver","prediction","joint"),strict=True))
ROUNDS = 6


def group_keys(i):
    if i!=0:
        raise ValueError("One shared slope computation")
    return KEYS


def moments(obs,rx,clean):
    if (obs.shape!=(3900,COUNT+2) or rx.shape!=(300,) or clean.ndim!=2 or len(clean)!=300
            or not torch.equal(torch.bincount(rx),rx.new_full((FOLDS,),60))):
        raise ValueError("Invalid physical group or cached reader")
    if not clean.isfinite().all() or not obs.isfinite().all() or (obs[:,-1]<=0).any():
        raise ValueError("Nonfinite grouped design")
    classes = clean.size(1)
    cell = rx*classes+clean.argmax(1)
    pair = cell.repeat_interleave(6)
    full = torch.cat((pair,pair,cell))
    d = obs[:,:-1].double()
    residual = d*obs[:,-1:].double().sqrt()
    twin = d[:1800]-d[1800:3600]
    grams = []
    for j in range(FOLDS*classes):
        a = residual[full==j]
        b = twin[pair==j]
        grams.append(a.T@a+.5*(b.T@b))
    return (torch.stack(grams).view(FOLDS,classes,COUNT+1,COUNT+1),
            torch.bincount(full,minlength=FOLDS*classes).view(FOLDS,classes))


def regret_fit(grams,sizes):
    keep = sizes>0
    grams,sizes = grams[keep],sizes[keep].double()
    if not len(sizes):
        raise ValueError("Empty robust fit")
    grams = grams/sizes[:,None,None]
    prior = sizes/sizes.sum()
    mean = (prior @ grams.flatten(1)).view(grams.shape[1:])
    diag = .04*mean.diagonal()[:-1]+.002
    dual = prior.log()
    trajectory = []
    for i in range(ROUNDS+1):
        p = .5*(prior+dual.softmax(0))
        g = (p @ grams.flatten(1)).view_as(mean)
        w = torch.linalg.solve(g[:-1,:-1]+torch.diag(diag),g[:-1,-1])
        # Compare within-group projected error to the corresponding zero edit.
        direction = torch.cat((w,w.new_tensor([-1.])))
        gap = ((grams @ direction)*direction).sum(1)-grams[:,-1,-1]
        relative = gap/(mean[-1,-1]+.001)
        dual = dual+.75*relative.clamp(-2.,2.)
        trajectory.append(torch.stack((gap.max(),prior@gap,p.max())))
    history = torch.stack(trajectory)
    if not w.isfinite().all() or not history.isfinite().all():
        raise ValueError("Invalid robust coefficients")
    return w,history


def solve(cells,counts,k):
    if k not in KEYS or cells.shape[:2]!=counts.shape or counts.shape[0]!=FOLDS:
        raise ValueError("Unknown grouping or source census")
    answers,records = [],[]
    for fold in range(FOLDS):
        include = torch.arange(FOLDS,device=counts.device)!=fold
        g,n = cells[include],counts[include]
        mode = CONFIG[k]
        if mode=="joint":
            g,n = g.flatten(0,1),n.flatten()
        else:
            axis = 1 if mode=="receiver" else 0
            g,n = g.sum(axis),n.sum(axis)
        coef,hist = regret_fit(g,n)
        answers.append(coef.view(TERMS*2,FEATURES))
        records.append(hist)
    return torch.stack(answers).float(),torch.stack(records)


def edits(data,coeff):
    _,basis,x = data
    v = (x @ coeff.flatten(0,1).T).reshape(len(x),FOLDS,TERMS,2)
    w = torch.view_as_complex(v.contiguous())
    return (w[:,:,:,None]*basis[:,None]).sum(2) if x.device.type=="cpu" else torch.bmm(w,basis)


class Recovery(base.Recovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG:
            raise ValueError("Wrong grouped margin model")
        super().__init__("RXT0",backbone,n)
        self.key = key

    def forward(self,y):
        if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=self.n:
            raise ValueError("Invalid observation")
        data = describe(y,self.backbone(y))
        return render(data[0],edits(data,self.coeff).mean(1))


@torch.no_grad()
def grouped(models,y):
    data = describe(y,next(iter(models.values())).backbone(y))
    return {k:render(data[0],edits(data,m.coeff).mean(1)) for k,m in models.items()}
