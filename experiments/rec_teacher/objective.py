from itertools import combinations
import torch
from torch import nn
from torch.nn import functional as F
from rec_model import Teacher, unit, distance
from common import K
from replay import cycle, tangent


def metric(z):
    # Repeated-chirp average for LoRa, original full aperture for WiSig.
    if z.size(-1) == 8192:
        a = z.reshape(-1, 8, 1024)
        c = (a*a[:, :1].conj()).mean(-1, keepdim=True)
        z = (a*(c.conj()/c.abs().clamp_min(1e-6))).mean(1)
    return unit(z)


def geometry(out, clean, tx):
    valid = tx >= 0
    a, b = metric(clean[valid]), metric(out[valid].flatten(0,1))
    d0 = distance(a[:,None], a[None,:])
    b = b.reshape(4,3,-1).transpose(0,1)
    d1 = distance(b[:,:,None], b[:,None,:])
    labels = tx[valid]
    pos = (labels[:,None] == labels[None,:]) & ~torch.eye(4,dtype=torch.bool,device=a.device)
    neg = labels[:,None] != labels[None,:]
    hi = d1.masked_fill(~pos, -3.).amax(-1)
    lo = d1.masked_fill(~neg, 3.).amin(-1)
    rel = ((d1+.005)/(d0+.005)).log()
    return F.smooth_l1_loss(rel, torch.zeros_like(rel)) + F.relu(.02 + hi - lo).mean()


class Training(nn.Module):
    def __init__(self, side, arm, **kwargs):
        super().__init__()
        self.teacher = Teacher(side, arm=arm, **kwargs)
        self.physical = nn.Linear(64,3)
        self.arm = arm
        self.side = side

    def reset_support(self):
        # The visit is a permutation. Previous supports cannot reappear as this visit's queries.
        self.support = [[] for _ in range(K[self.side])]
        self.rotation = 0

    def open_margin(self,query,clean,labels):
        known = [i for i,rows in enumerate(self.support) if len(rows)==5]
        loss = query.new_zeros(())
        if len(known)==K[self.side]:
            pairs = list(combinations(known,2))
            a,b = pairs[self.rotation%len(pairs)]
            self.rotation += 1
            centers = F.normalize(torch.stack([torch.stack(g).mean(0) for g in self.support]),dim=1)
            y = labels.repeat_interleave(3)
            q = F.normalize(query,dim=1)
            d = 1-q@centers.T
            pos = d.gather(1,y[:,None]).squeeze(1)
            drop = (y==a)|(y==b)
            mask = torch.zeros_like(d,dtype=torch.bool)
            mask[:,[a,b]] = True
            nearest = d.masked_fill(mask,4.).amin(1)
            neg = d.masked_fill(mask | F.one_hot(y,K[self.side]).bool(),4.).amin(1)
            base = 1-F.normalize(clean,dim=1)@centers.T
            radius = base.gather(1,labels[:,None]).flatten().repeat_interleave(3)
            loss = torch.where(drop,F.relu(.04+radius-nearest),F.relu(.04+pos-neg)).mean()
        for t,h in zip(labels.tolist(),clean.detach()):
            self.support[t] = (self.support[t]+[h.clone()])[-5:]
        return loss

    def forward(self, batch, guide=None):
        y, x, inverse, tx, rx, phy, samples, kernel, taps, image, quiet = batch
        x = unit(x)
        net, arm = self.teacher, self.arm
        ctx = net.encode(torch.cat([y, x]))
        z, stages, gains = net.decode(ctx)
        def restore(t):
            return t[:120].index_select(0,inverse).reshape(40,3,-1)
        restored, code = restore(z), restore(ctx[4]).float()
        target = x[:,None].expand_as(restored)
        loss_wave = distance(restored,target).mean()
        ident = distance(z[120:], x).mean()
        local = distance(restore(stages[1]),target).mean()+distance(restore(stages[-1]),target).mean()
        ph = torch.stack([phy[...,4]/30,phy[...,5].clamp_min(.01).log()/3,phy[...,6]/2],-1).clamp(-3,3)
        signal = F.smooth_l1_loss(self.physical(code).float(),ph)
        loss = loss_wave+.4*ident+.12*local+.02*signal
        zero = loss.new_zeros(())
        positive = pair = swap = adversary = guidance = zero
        positive = geometry(restored,x,tx)
        loss = loss+.04*positive
        pair = distance(restored[:,0],restored[:,1]).mean()
        loss = loss+.1*pair
        shared = inverse[::3]
        packed = tuple(t.index_select(0,shared) for t in ctx)
        # Swap opposite members symmetrically within each random group of four.
        exchanged = packed[4].view(10,4,-1).roll(2,1).reshape(40,-1)
        other = net.decode(packed, exchanged)[0]
        swap = distance(other,x).mean()+.025*F.mse_loss(packed[4].float(),exchanged.float())
        loss = loss+.2*swap
        with torch.autocast("cuda",enabled=False):
            valid = tx>=0
            logits,feats = guide(restored.flatten(0,1))
            with torch.no_grad():
                _,clean_f = guide(x)
            anchors = clean_f.repeat_interleave(3,0)
            guidance = .15*(1-F.cosine_similarity(feats,anchors)).mean()
            if self.side=="lora":
                a = logits.reshape(40,3,K[self.side])[valid].flatten(0,1)
                truth = tx[valid].repeat_interleave(3)
                one = F.one_hot(truth,K[self.side]).bool()
                margin = a.gather(1,truth[:,None]).squeeze(1)-a.masked_fill(one,-1e6).amax(1)
                guidance = guidance+.015*F.cross_entropy(a,truth)+.003*F.relu(1-margin).mean()
            if arm:
                q = F.normalize(feats,dim=1)
                a = F.normalize(anchors,dim=1)
                d0 = (1-a@a.T).clamp_min(0)
                d1 = (1-q@q.T).clamp_min(0)
                # Match relative distances. Unlabeled pairs carry no identity sign.
                rel = ((d1+.02)/(d0+.02)).log()
                _,clean_out = guide(z[120:])
                guidance = guidance+.12*F.smooth_l1_loss(rel,torch.zeros_like(rel)) + .18*(
                    1-F.cosine_similarity(clean_out,clean_f)).mean()
            if arm=="OPEN":
                vector = feats.reshape(40,3,-1)[valid].flatten(0,1)
                guidance = guidance+.25*self.open_margin(vector,clean_f[valid],tx[valid])
            risk = zero
            if arm=="SAFE":
                with torch.no_grad():
                    _,before = guide(y[inverse])
                    improvement = (F.cosine_similarity(feats,anchors)-
                                   F.cosine_similarity(before,anchors))
                    goal = (improvement/.025).sigmoid()
                prob = gains[:120,4][inverse].clamp(.001,.999)
                risk = .025*F.binary_cross_entropy(prob,goal)
                guidance = guidance+risk
            if arm=="RX":
                # L-only, center within TX and compare the two acquisition receivers.
                v = q.reshape(40,3,-1)[valid]
                t = tx[valid]
                same = (t[:,None]==t[None,:]).float()/2
                center = torch.einsum("ij,jkd->ikd",same,v)
                h = F.normalize(v-center,dim=2).flatten(0,1)
                adversary = F.cross_entropy(self.domain(1.05*h.detach()-.05*h),rx[valid].repeat_interleave(3))
            loss = loss+guidance+.15*adversary
            physical = derivative = zero
            if arm in ("REPLAY","JOINT","RX","SAFE"):
                physical = cycle(restored[valid,1],x[valid],kernel,taps,image,quiet)
                loss = loss+.10*physical
            if arm in ("TAN","JOINT","RX","SAFE"):
                derivative,_,_ = tangent(net,samples)
                loss = loss+.025*derivative
        return loss, torch.stack([loss, loss_wave, ident, signal, positive, pair, swap,
                                  adversary, guidance, gains[:,3].mean(), physical, derivative]).detach()
