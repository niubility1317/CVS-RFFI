"""Cross-branch residual fitting in the output frame, with source-only supervision."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import Residual, delay, power

WIDTH=64
LIMITS=(.18,.12,.18,.10,.40,.32)
RIDGE=.25


def system(z,s,timing,state):
    # Observables only. Match the existing N5 numerical timing convention once.
    q,_,delta,basis,_=state
    all_dirs=torch.cat((basis,delta[:,None],s[:,None]),1)
    if timing is not None:
        prob=timing.softmax(1)[:,1:,None]
        all_dirs=all_dirs+prob*(delay(all_dirs,-24)-all_dirs)
    dirs=torch.cat((all_dirs[:,:-1],z[:,None]-all_dirs[:,-1:]),1)
    b,k,n=dirs.shape
    blocks=dirs.reshape(b,k,-1,WIDTH).transpose(1,2)
    real=torch.view_as_real(blocks).flatten(-2)
    scale=(real.square().sum(-1)/WIDTH+.0001).sqrt()
    unit=real/scale[...,None]
    gram=unit@unit.transpose(-1,-2)/WIDTH
    return blocks,scale,unit,gram


def correlations(unit,error):
    target=torch.view_as_real(error.reshape(len(error),-1,WIDTH)).flatten(-2)
    return (unit@target.unsqueeze(-1)).squeeze(-1)/WIDTH


def correction(parts,h,limits,kind):
    blocks,scale,_,gram=parts
    if kind=="direct":
        a=h.tanh()*limits
    else:
        if kind=="diagonal":
            coeff=h/(gram.diagonal(dim1=-2,dim2=-1)+RIDGE)
        else:
            mat=gram+RIDGE*torch.eye(len(LIMITS),device=h.device,dtype=h.dtype)
            coeff=torch.linalg.solve_ex(mat,h.unsqueeze(-1))[0].squeeze(-1)
        a=(coeff/(scale*limits)).tanh()*limits
    return (blocks*a.unsqueeze(-1)).sum(2)


class JointResidual(nn.Module):
    def __init__(self,kind,risk):
        super().__init__()
        self.kind,self.risk=kind,risk
        self.register_buffer("limits",torch.tensor(LIMITS))
        # The correlations between observable directions are available in every arm.
        self.body=nn.Sequential(nn.Conv1d(46,96,1),*[Residual(96,d) for d in (1,2,4,8)])
        self.pool=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(96,96,1),nn.SiLU())
        self.out=nn.Conv1d(96,6,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if risk:
            self.gain=nn.Conv1d(96,1,1)
            nn.init.zeros_(self.gain.weight)
            nn.init.zeros_(self.gain.bias)

    def forward(self,z,s,timing,state):
        # A residual-only update. Its basis must not move to game its own supervision.
        with torch.no_grad():
            parts=system(z,s,timing,state)
            _,scale,unit,gram=parts
            features=torch.cat((gram.flatten(2),scale.log()/4.,state[0].detach()),-1)
        body=self.body(features.transpose(1,2))
        h=body+self.pool(body)
        raw=self.out(h).transpose(1,2)
        inner=raw if self.kind=="direct" else .15*raw.tanh()
        proposed=correction(parts,inner,self.limits,self.kind)
        score=self.gain(h).squeeze(1) if self.risk else None
        delta=proposed if score is None else proposed*(.2+.8*score.sigmoid())[...,None]
        return z+delta.flatten(1),(z.detach(),unit,inner,proposed.detach(),score)

    def supervise(self,info,t,*,fit):
        base,unit,inner,proposed,score=info
        error=t.detach()-base
        value=0.
        if fit:
            wanted=correlations(unit,error).clamp(-.15,.15)
            value=.03*F.smooth_l1_loss(inner/.05,wanted/.05,beta=.25)
        if self.risk:
            before=error.reshape_as(proposed)
            energy=power(before).mean(2)
            benefit=(energy-power(before-proposed).mean(2))/(energy+.002)
            value=value+.02*F.smooth_l1_loss(score.tanh(),(benefit*5.).clamp(-1,1),beta=.25)
        return value
