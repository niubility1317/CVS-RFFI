"""Learn a branch-symmetric joint solve and audit both contributions at equal dose."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_packet_opportunity as opportunity


cg = opportunity.cg
adoption, fixed, study, prior, compact, dual, eq = cg.adoption, cg.fixed, cg.study, cg.prior, cg.compact, cg.dual, cg.eq
cross = cg.cross
SEED, STEPS = 2026121601, 2600
SIZES = (1500, 360, 450, 450)
DOSE, RATES = cg.DOSE, cg.RATES
NAMES = ("reference", "own", "peer", "joint", "own_radial", "peer_radial", "joint_radial")
POLICIES = ("choose_direction", "choose_joint", "choose_joint_protected")
EXTRAS = 9


def aligned_innovation(a, b, update, width):
    n = a.shape[-1]
    radius = width // 16
    center = torch.arange(n,device=a.device).reshape(-1,width)
    shifts = torch.arange(-radius,radius+1,device=a.device)
    index = center[:,None] + shifts[None,:,None]
    inside = (index>=0)&(index<n)
    index = index.clamp(0,n-1)
    reference = a.unflatten(-1,(-1,width))[:,:,None]
    donor = b[:,index]
    corr = (reference.conj()*donor*inside).sum(-1)
    aa = (reference.abs().square()*inside).sum(-1)
    bb = (donor.abs().square()*inside).sum(-1)
    coherence = (corr.abs()/(aa*bb).clamp_min(1e-12).sqrt()).clamp(0.,1.)
    choice = (coherence-.012*shifts.abs()).argmax(-1,keepdim=True)
    c = corr.gather(-1,choice)
    magnitude = c.abs() / bb.gather(-1,choice).clamp_min(1e-8)
    gain = magnitude.clamp(.4,2.5) * c / c.abs().clamp_min(1e-8)
    shift = shifts[choice.squeeze(-1)]
    idx = center[None]+shift[...,None]
    moved = update.gather(1,idx.clamp(0,n-1).flatten(1)).unflatten(-1,(-1,width))
    return moved*gain*((idx>=0)&(idx<n)), coherence.gather(-1,choice).squeeze(-1), shift


def normal_basis(pool, h, error, width):
    observed = (cross.delays(pool.flatten(-2))*h[:,None]).sum(-1)
    observed = observed.unflatten(-1,(-1,width)).transpose(1,2)
    local = error.unflatten(-1,(-1,width))
    gram = (observed @ observed.conj().transpose(-1,-2)).real / width
    g = (observed.conj()*local[:,:,None]).real.mean(-1)
    diag = gram.diagonal(dim1=-2,dim2=-1)
    ridge = (.15*diag.mean(-1)).clamp_min(1e-6)
    matrix = gram + ridge[...,None,None]*torch.eye(2,device=gram.device)
    weight = torch.linalg.solve(matrix,g[...,None]).squeeze(-1)
    solo = g / (diag+ridge[...,None])
    basis = pool.transpose(1,2)
    first = basis[:,:,0]*solo[...,0,None]
    second = basis[:,:,1]*solo[...,1,None]
    joint = (basis*weight[...,None]).sum(2)
    cos = gram[...,0,1] / (diag[...,0]*diag[...,1]).clamp_min(1e-12).sqrt()
    return torch.stack((first,second,joint),1), g, weight, cos


def preparation(y, ends, mids, side_index, width):
    a, b = ends[:,side_index], ends[:,1-side_index]
    own = (a-mids[:,side_index]).unflatten(-1,(-1,width))
    peer, coherence, lag = aligned_innovation(a,b,b-mids[:,1-side_index],width)
    wave = a.unflatten(-1,(-1,width))
    floor = .04*eq.power(y).sqrt()[:,None,None]
    strength = wave / wave.abs().clamp_min(floor+1e-7)
    observed = y.unflatten(-1,(-1,width))
    valid = (observed.abs()>floor)&(wave.abs()>floor)
    base = torch.stack((own,peer),1)*valid[:,None]
    radial = (base*strength[:,None].conj()).real*strength[:,None]
    h,error,drift = cross.crossfit(y,a,width)
    unrestricted,g,w,c = normal_basis(eq.unit_direction(base),h,error,width)
    amplitude,g2,w2,c2 = normal_basis(eq.unit_direction(radial),h,error,width)
    candidate = torch.cat((unrestricted,amplitude),1)
    support = (coherence>.55)&(valid.float().mean(-1)>.65)
    signal = eq.power(observed).sqrt().clamp_min(1e-7)
    support = support & (eq.power(candidate).sqrt()>1e-6*signal[:,None]).all(1)
    patch = DOSE * eq.unit_direction(candidate)*signal[:,None,:,None]
    support = support & (patch.abs()<=eq.AMP_CAP*wave[:,None].abs()+1e-8).all(-1).all(1)
    local = torch.stack((coherence,lag/width,c,c2,g[...,0]/signal,g[...,1]/signal,
                         w[...,0]/signal,w[...,1]/signal,(w2[...,0]-w2[...,1])/signal),-1)
    return a, b, patch, support, h, error, drift, local


@torch.no_grad()
def observations(y, ends, mids):
    width = 32 if y.shape[-1]==256 else 128
    both = [preparation(y,ends,mids,k,width) for k in range(2)]
    common = both[0][3]&both[1][3]
    ys = y.unflatten(-1,(-1,width))
    reference = eq.power(y).sqrt().clamp_min(1e-7)
    expected = DOSE*eq.power(ys).sqrt()*common
    waves, features = [], []
    for a,b,patch,_,h,residual,drift,local in both:
        x = a.unflatten(-1,(-1,width))
        edits = x[:,None]+patch*common[:,None,:,None]
        actual = eq.power(edits-x[:,None]).sqrt()
        if ((actual-expected[:,None]).abs()/reference[:,None,None]).amax()>1e-6:
            raise ValueError("Joint and single-innovation candidates must match real edit RMS")
        menu = torch.cat((a[:,None],edits.flatten(-2)),1)
        f = cross.describe(y,menu,a,b,h,residual,drift,width)
        f = torch.cat((f,local[:,None].expand(-1,len(NAMES),-1,-1)),-1).clamp(-32.,32.)
        waves.append(menu)
        features.append(f)
    return torch.stack(waves,1),torch.stack(features,1).half(),common


class SharedRank(nn.Module):
    def __init__(self):
        super().__init__()
        dim = cross.FEATURES+cross.PHYSICAL+EXTRAS
        self.local = nn.Sequential(nn.LayerNorm(2*dim),nn.Linear(2*dim,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.query = nn.Conv1d(48,48,3,padding=1)
        self.attention = nn.Conv1d(48,1,1)
        self.head = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,80),nn.SiLU(),nn.Linear(80,4))

    def forward(self,x,support):
        relative = (x-x[:,:,:1])/DOSE
        f = self.local(torch.cat((x,relative),-1).clamp(-32.,32.))
        b,a,c,w,d = f.shape
        f = f.reshape(b*a*c,w,d).transpose(1,2)
        f = f + torch.sigmoid(self.query(f))*f
        mask = support[:,None,None,:].expand(b,a,c,w).reshape(b*a*c,1,w)
        # Reference-only scores still have valid IQ evidence when no joint window is eligible.
        use = torch.where(mask.any(-1,keepdim=True),mask,torch.ones_like(mask))
        weights = self.attention(f).masked_fill(~use,-100.).softmax(-1)
        summary = torch.cat(((f*weights).sum(-1),(f*use).sum(-1)/use.sum(-1),
                             f.masked_fill(~use,-100.).amax(-1)),1).reshape(b,a,c,-1)
        ref = summary[:,:,:1,:48].expand(-1,-1,c,-1)
        return self.head(torch.cat((summary,ref),-1))


def utility(z, protect):
    gain,harm = (z[...,1:3]-z.new_tensor((4.,5.)).log()).sigmoid().unbind(-1)
    return gain - (2.75 if protect else 1.)*harm + .10*z[...,3]


@torch.no_grad()
def readouts(model,x,support,tie):
    z = model(x.float(),support)
    reference = z[:,:,0,0]
    i = torch.arange(len(x),device=x.device)
    anchor = torch.where(reference[:,0]==reference[:,1],tie,reference.argmax(1))
    values = [utility(z[i,anchor],False),utility(z[i,anchor],False),utility(z[i,anchor],True)]
    menus = ((1,2,3,4,5,6),(3,6),(3,6))
    output = []
    for value, allowed in zip(values,menus,strict=True):
        allowed = torch.tensor(allowed,device=x.device)
        score,idx = value[:,allowed].max(-1)
        output.append((allowed[idx],score))
    return z,anchor,torch.stack([p[0] for p in output],1),torch.stack([p[1] for p in output],1)


def fit(panes,side):
    x,support,hit,margin,*_=(torch.cat(z) for z in zip(*panes,strict=True))
    truth=hit[:,:2*len(NAMES)].unflatten(1,(2,len(NAMES)))
    margin=margin[:,:2*len(NAMES)].unflatten(1,(2,len(NAMES)))
    repair=~truth[:,:,:1]&truth[:,:,1:]
    harm=truth[:,:,:1]&~truth[:,:,1:]
    event=repair.long()-harm.long()
    comparative=((event!=event[:,:,:1]).flatten(1).any(1)) & support.any(1)
    rare=torch.where(comparative | (truth[:,0,0]!=truth[:,1,0]))[0]
    rng=torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model=SharedRank().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.006)
    for step in range(1,STEPS+1):
        j=torch.randint(len(x),(64,),generator=rng)
        if len(rare):
            j=torch.cat((j,rare[torch.randint(len(rare),(24,),generator=rng)]))
        z=model(x[j].float().cuda(),support[j].cuda())
        hard_truth=truth[j].float().cuda()
        winner=F.binary_cross_entropy_with_logits(z[:64,:,:,0],hard_truth[:64])
        target=torch.stack((repair[j],harm[j]),-1).float().cuda()
        transition=F.binary_cross_entropy_with_logits(z[:64,:,1:,1:3],target[:64],pos_weight=z.new_tensor((4.,5.)))
        offset=((margin[j,:,1:]-margin[j,:,:1])/.22).asinh().cuda()
        differential=F.smooth_l1_loss(z[:64,:,1:,3],offset[:64])
        e=event[j].cuda()
        better=e[:,:,:,None]>e[:,:,None,:]
        merit=utility(z[:,:,1:],True)
        rank=(better*F.softplus(.10+merit[:,:,None,:]-merit[:,:,:,None])).sum()/better.sum().clamp_min(1)
        loss=winner+.60*transition+.60*differential+.70*rank
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,800,1700,STEPS):
            print("PAWR_SYMMETRIC_INNOVATION_FIT",side,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def cache(project,side,paths,parent,reader,bank,rows,batch,role):
    if role!="cal":
        target=torch.cat([reader(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if role=="held":
        pawr,amp,dose,limit=compact.teacher(project,side)
    panels=[]
    for view,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        pieces=[]
        for j in range(0,len(packets),batch):
            y=packets[j:j+batch].cuda()
            ends,mids=paths(y)
            waves,x,support=observations(y,ends,mids)
            hit=torch.empty((len(y),0),device=y.device,dtype=torch.bool)
            margin=torch.empty((len(y),0),device=y.device)
            old=study.parent_index(y,ends,mids,parent)
            if role!="cal":
                inputs=waves.flatten(1,2)
                if role=="held":
                    inputs=torch.cat((inputs,compact.forward(pawr,amp,dose,limit,y)[:,None]),1)
                logits=study.classified(reader,inputs,batch,dual.identity.CLASSES_PER_SIDE[side])
                label=target[j:j+len(y)]
                hit=logits.argmax(2)==label[:,None]
                margin=cg.fusion.stage.target_margin(logits,label)
            # Store only the IQ tie-break from the original waveforms.
            tie=study.branch.waveform_order(torch.cat((ends,mids),-1))
            pieces.append(tuple(v.cpu() for v in (x,support,hit,margin,old,tie)))
        pane=tuple(torch.cat(z) for z in zip(*pieces,strict=True))
        if not all(bool(v.isfinite().all()) for v in pane):
            raise ValueError("Nonfinite bilateral innovation evidence")
        panels.append(pane)
        print("PAWR_SYMMETRIC_INNOVATION_CACHE",side,role,view,len(rows),flush=True)
    return panels


@torch.no_grad()
def score(model,pane,batch):
    x,support,_,_,_,tie=pane
    outputs=[]
    for f,m,t in zip(x.split(batch),support.split(batch),tie.split(batch),strict=True):
        f,m,t=f.cuda(),m.cuda(),t.cuda()
        z,anchor,action,merit=readouts(model,f,m,t)
        outputs.append(tuple(v.cpu() for v in (z,anchor,action,merit)))
    return tuple(torch.cat(z) for z in zip(*outputs,strict=True))


def evaluate(pane,pred,thresholds,side):
    _,support,hit,_,old,_=pane
    z,anchor,action,merit=pred
    a=hit[:,:2*len(NAMES)].unflatten(1,(2,len(NAMES)))
    native=a[:,0 if side=="wisig" else 1,0]
    native_dura,native_gain=a[:,:,0].unbind(1)
    pawr=hit[:,-1]
    row=torch.arange(len(hit))
    ref=a[row,anchor,0]
    old_ref=a[row,old,0]
    active=support.any(1)
    present=torch.where(active)[0]
    every=torch.ones_like(active)
    panel=a[row,anchor]
    compare=fixed.robust.compare
    rad=torch.tensor((0,0,0,0,1,1,1))
    only_own=torch.tensor((0,1,1,1,4,4,4))
    only_peer=torch.tensor((0,2,2,2,5,5,5))
    selections={}
    for ri,rate in enumerate(RATES):
        policies=selections[str(rate)]={}
        for j,p in enumerate(POLICIES):
            chosen=action[:,j]
            ranked=present[merit[present,j].argsort(descending=True,stable=True)]
            matched=torch.zeros_like(active)
            matched[ranked[:round(rate*len(hit))]]=True
            out=policies[p]={}
            for name,write in (("matched",matched),("calibrated",active&(merit[:,j]>thresholds[ri,j]))):
                final=torch.where(write,panel[row,chosen],ref)
                own=torch.where(write,panel[row,only_own[chosen]],ref)
                peer=torch.where(write,panel[row,only_peer[chosen]],ref)
                solo_action=1+3*rad[chosen]
                dura_only=torch.where(write,a[row,0,solo_action],native_dura)
                gain_only=torch.where(write,a[row,1,solo_action],native_gain)
                out[name]=dict(writes=int(write.sum()),windows=int(support[write].sum()),correct=int(final.sum()),
                    vs_native=compare(final,native,every),vs_pawr=compare(final,pawr,every),
                    vs_previous_ref=compare(final,old_ref,every),vs_ref=compare(final,ref,every),
                    vs_own=compare(final,own,write),vs_peer=compare(final,peer,write),
                    vs_dura_only=compare(final,dura_only,every),vs_gain_only=compare(final,gain_only,every),
                    ref_choice=torch.bincount(anchor,minlength=2).tolist(),
                    active_references=torch.bincount(anchor[write],minlength=2).tolist(),
                    candidate=torch.bincount(chosen[write],minlength=len(NAMES)).tolist(),
                    possible=int((write&~ref&panel[:,1:].any(1)).sum()))
    unique=~ref&~panel[:,(1,2,4,5)].any(1)&panel[:,(3,6)].any(1)&active
    return dict(rows=len(hit),native=int(native.sum()),dura=int(native_dura.sum()),gain=int(native_gain.sum()),
        pawr=int(pawr.sum()),reference=int(ref.sum()),previous_reference=int(old_ref.sum()),active=int(active.sum()),
        joint_only_oracle=int(unique.sum()),directions_oracle=int((~ref&panel[:,1:].any(1)&active).sum()),rates=selections)


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    recognize=dual.identity.reader(project,side)
    study.smoke(paths,parent,recognize,side)
    fake=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    models=SharedRank().cuda().eval()
    with torch.no_grad():
        e,m=paths(fake)
        waves,x,s=observations(fake,e,m)
        w1,x1,s1=observations(fake,e.flip(1),m.flip(1))
        torch.testing.assert_close(waves.flip(1),w1)
        torch.testing.assert_close(x.flip(1),x1)
        torch.testing.assert_close(s,s1)
        torch.testing.assert_close(models(x.float(),s).flip(1),models(x1.float(),s1))
        order = torch.cat((e,m),-1)
        tie = study.branch.waveform_order(order)
        a = readouts(models,x,s,tie)[1]
        b = readouts(models,x1,s1,study.branch.waveform_order(order.flip(1)))[1]
        torch.testing.assert_close(1-a,b)
        tied = torch.cat((e[:,:1].expand_as(e),m),-1)
        ordinary = study.branch.waveform_order(tied)
        torch.testing.assert_close(1-ordinary,study.branch.waveform_order(tied.flip(1)))
    print("PAWR_SYMMETRIC_INNOVATION_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    excluded=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),(cg.profile.SIZES,cg.profile.SEED),
              (cg.SIZES,cg.SEED),(opportunity.SIZES,opportunity.SEED))
    bank,(train,cal,*hold)=adoption.source(project,side,sizes=SIZES,seed=SEED,exclude_adoption=True,exclude_partitions=excluded)
    args=project,side,paths,parent,recognize,bank
    model=fit(cache(*args,train,batch,"fit"),side)
    cal_panes=cache(*args,cal,batch,"cal")[1:]
    values=torch.cat([score(model,p,batch)[-1][p[1].any(1)] for p in cal_panes])
    if not len(values):
        raise ValueError("No common bilateral window support on IQ calibration")
    cuts=torch.quantile(values,torch.tensor([1-r for r in RATES]),dim=0)
    compact.save(out/"symmetric-innovation.pt",dict(side=side,model=model.state_dict(),actions=NAMES,
                                                   policies=POLICIES,cuts=cuts,dose=DOSE))
    panels=[[evaluate(p,score(model,p,batch),cuts,side) for p in cache(*args,h,batch,"held")] for h in hold]
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(train),calibration=len(cal),hold=[len(h) for h in hold],
        dose=DOSE,actions=NAMES,policies=POLICIES,panels=panels,elapsed_seconds=time.perf_counter()-start,
        claim="Branch-symmetric own-side source U. Both innovation ablations preserve reference, windows and dose."))
    print("PAWR_SYMMETRIC_INNOVATION_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
