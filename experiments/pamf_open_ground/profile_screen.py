"""Screen whole L-only identities for cross-receiver matchability before propagation."""
import numpy as np
import torch
from torch.nn import functional as F

from . import virtual
from .source import require

SEED = 2027010242
PLANS = {f'{name}{key}{den}_e75':[name,screen,1/den] for den in (16,4)
         for name in ('tone','field') for key,screen in (('First',False),('Match',True))}
ROLES = {k:[[.5,.5] if v[0]=='field' else [0,0],0,.25] for k,v in PLANS.items()}
COLUMNS = ['open_raw','open_scaled','grad_samples','open_grad','native_grad','grad_cosine']


def extra_draws(draws):
    """Four distinct extra L residuals, disjoint from the 5 support and 6 query residuals."""
    require(draws.ndim==3 and draws.shape[0]==15 and draws.shape[2]==11,
            'Wrong membership donor layout')
    rng=np.random.default_rng(SEED)
    taken=draws
    for _ in range(4):
        sample=rng.integers(420,size=draws.shape[:2])
        repeat=(sample[...,None]==taken).any(-1)
        while repeat.any():
            sample[repeat]=rng.integers(420,size=int(repeat.sum()))
            repeat=(sample[...,None]==taken).any(-1)
        taken=np.concatenate((taken,sample[...,None]),axis=2)
    return np.ascontiguousarray(taken[...,11:])


def evidence(ref,query,known,tau):
    """Per identity, compare all 120 ordered receiver and day changes."""
    require(ref.shape==query.shape and ref.ndim==3 and ref.shape[0]==15
            and known.shape==(15,6,ref.shape[-1]), 'Wrong source feature bank')
    own=torch.einsum('and,bnd->abn',ref,query)
    rival=torch.einsum('akd,bnd->abnk',known,query).amax(-1)
    j=torch.arange(15,device=own.device)
    mask=(j[:,None]//3!=j[None,:]//3)&(j[:,None]%3!=j[None,:]%3)
    own,rival=own[mask],rival[mask]
    near=torch.sigmoid(40*(rival-tau))
    score=(torch.sigmoid(80*(own-tau))*torch.sigmoid(80*(own-rival))*4*near*(1-near)).mean(0)
    accepted=(own>=tau)&(own>rival)
    reject=rival<tau
    return torch.stack([score,accepted.float().mean(0),reject.float().mean(0),
                        (accepted&reject).float().mean(0),own.mean(0),rival.mean(0)],1)


def choose(packets,values,select):
    """Choose one recipe for every slot. The final two draws are audit-only."""
    options=torch.stack(packets)
    fit,test=(torch.stack(s) for s in zip(*values))
    require(options.shape[:2]==(4,15) and options.shape[2]==fit.shape[1]
            and fit.shape==test.shape and fit.shape[0]==4 and fit.shape[2]==6
            and bool(torch.isfinite(fit).all()&torch.isfinite(test).all()),'Bad source screening')
    winner=fit[:,:,0].argmax(0) if select else torch.zeros_like(fit[0,:,0],dtype=torch.long)
    ix=torch.arange(winner.numel(),device=winner.device)
    chosen=options[winner,:,ix].transpose(0,1).contiguous()
    return chosen,dict(picks=torch.bincount(winner,minlength=4).tolist(),
        fit_first=fit[0].mean(0).tolist(),fit_selected=fit[winner,ix].mean(0).tolist(),
        audit_first=test[0].mean(0).tolist(),audit_selected=test[winner,ix].mean(0).tolist())


class Screen:
    def __init__(self,plan,reader,clean):
        require(plan in PLANS.values() and not reader.training and
                not any(p.requires_grad for p in reader.parameters()) and clean.shape==(6300,160),
                'Frozen E50 and original L samples required')
        self.plan=plan
        self.reader=reader
        self.known=F.normalize(F.normalize(clean,dim=-1).reshape(15,6,70,160).mean(2),dim=-1)

    @torch.no_grad()
    def build(self,obs,original,draws,tau):
        from . import field_profiles, radio_realism, counterfactual, outsiders
        from .worker import array
        require(obs.shape==(15,6,70,256) and draws.shape==(15,1728,11)
                and original.shape==(15,1728,256) and not self.reader.training,
                'Only original labeled ground cells and their own observations')
        def put(a):
            return torch.utils.dlpack.from_dlpack(np.ascontiguousarray(a)).to(obs.device)
        donors=put(extra_draws(draws))
        d=torch.arange(15,device=obs.device)[:,None]
        cell=obs.mean(2)
        center=cell.mean(1,keepdim=True)
        residual=(obs-cell[:,:,None]).flatten(1,2)
        cells=array(cell).astype(np.complex128)
        family=torch.arange(1728,device=obs.device)%6
        method,select,_=self.plan
        def encode(x):
            x=virtual.normalize(x)
            v=torch.stack((x.real,x.imag),dim=-2).reshape(-1,2,256)
            h=torch.cat([self.reader.features(j) for j in v.split(128)])
            return F.normalize(h,dim=-1).reshape(15,1728,160)
        packets,values=[],[]
        for i in range(4):
            if method=='tone':
                mu=cells.mean(1,keepdims=True)
                off=original if i==0 else put(radio_realism.tone(mu[:,0],cells-mu,outsiders.RADIO+100*i,1728).astype(np.complex64))
                x=center+.75*(cell[:,family]-center)+off
            else:
                base=field_profiles.components(cells,counterfactual.DRAW+100*i,1728)
                x=center+put(field_profiles.variant(base,[.5,.5]).astype(np.complex64))
            packets.append(x)
            def measure(j):
                a,b=(encode(x+residual[d,donors[:,:,z]]) for z in (j,j+1))
                return evidence(a,b,self.known,tau)
            values.append((measure(0),measure(2)))
            print('SOURCE_IDENTITY_SET',method,i,flush=True)
        x,stats=choose(packets,values,select)
        stats.update(profile_style=method,screen=select,screen_seed=SEED,
                     proposals=6912,previews=414720,open_scale=self.plan[-1])
        return x,stats


def balance(open_loss,real_loss,native,index,scale):
    """Scale only the pOwn54 extension. Measure the two gradients before they enter the encoder."""
    require(scale in (1/16,1/4),'Unexpected weight')
    scaled=scale*open_loss
    grad=native.new_zeros(4)
    if index%111==0:
        a,b=(torch.autograd.grad(q,native,retain_graph=True)[0].detach() for q in (scaled,real_loss))
        # Only the same 18 measured probes occur on both branches on every step.
        a,b=(v[30:48].reshape(-1) for v in (a,b))
        grad=torch.stack([a.new_ones(()),a.norm(),b.norm(),F.cosine_similarity(a,b,dim=0)])
    return scaled+real_loss,torch.cat([torch.stack([open_loss.detach(),scaled.detach()]),grad])
