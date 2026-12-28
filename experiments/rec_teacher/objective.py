import torch
from torch import nn
from torch.nn import functional as F
from rec_model import Teacher, unit, distance
from common import K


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


class Discriminator(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.inner = nn.Linear(64,128)
        self.out = nn.Linear(128,n)

    def forward(self, code, target, confusion):
        if not confusion:
            # Identity forward, negative encoder gradient, normal discriminator gradient.
            z = 1.04*code.detach()-.04*code
            return F.cross_entropy(self.out(F.silu(self.inner(z))), target)
        pred = self.out(F.silu(self.inner(code.detach())))
        h = F.silu(F.linear(code,self.inner.weight.detach(),self.inner.bias.detach()))
        logits = F.linear(h,self.out.weight.detach(),self.out.bias.detach()).float()
        # Both source margins are balanced by design, including RX on all source packets.
        return F.cross_entropy(pred,target) - .04*F.log_softmax(logits,1).mean()


class Training(nn.Module):
    def __init__(self, side, arm, **kwargs):
        super().__init__()
        self.teacher = Teacher(side, **kwargs)
        self.tx_head = Discriminator(K[side])
        self.rx_head = Discriminator(5)
        self.physical = nn.Linear(64,3)
        self.arm = arm
        self.side = side

    def forward(self, batch, guide=None):
        y, x, inverse, tx, rx, phy = batch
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
        if arm not in ("I","B"):
            positive = geometry(restored,x,tx)
            loss = loss+.04*positive
        if arm not in ("I","B","P"):
            pair = distance(restored[:,0],restored[:,1]).mean()
            loss = loss+.1*pair
        if arm not in ("I","B","P","X"):
            shared = inverse[::3]
            packed = tuple(t.index_select(0,shared) for t in ctx)
            # Swap opposite members symmetrically within each random group of four.
            exchanged = packed[4].view(10,4,-1).roll(2,1).reshape(40,-1)
            other = net.decode(packed, exchanged)[0]
            swap = distance(other,x).mean()+.025*F.mse_loss(packed[4].float(),exchanged.float())
            loss = loss+.2*swap
        if arm in ("T","R","TR","CT","CR","CTR"):
            confusion = arm.startswith("C")
            if "T" in arm:
                valid = tx >= 0
                adversary = adversary+self.tx_head(code[valid].flatten(0,1),tx[valid].repeat_interleave(3),confusion)
            if "R" in arm:
                adversary = adversary+self.rx_head(code.flatten(0,1),rx.repeat_interleave(3),confusion)
            loss = loss+.15*adversary
        if arm in ("F","L","G"):
            with torch.autocast("cuda",enabled=False):
                valid = tx >= 0
                use = restored if arm != "L" else restored[valid]
                logits, feats = guide(use.flatten(0,1))
                if arm in ("F","G"):
                    with torch.no_grad():
                        _, clean_f = guide(x)
                    guidance = guidance+.15*(1-F.cosine_similarity(feats,clean_f.repeat_interleave(3,0))).mean()
                if arm in ("L","G"):
                    a = logits.reshape(-1,3,K[self.side])
                    a = (a[valid] if arm == "G" else a).flatten(0,1)
                    truth = tx[valid].repeat_interleave(3)
                    one = F.one_hot(truth, K[self.side]).bool()
                    margin = a.gather(1,truth[:,None]).squeeze(1)-a.masked_fill(one,-1e6).amax(1)
                    guidance = guidance+.015*F.cross_entropy(a,truth)+.003*F.relu(1-margin).mean()
                loss = loss+guidance
        return loss, torch.stack([loss, loss_wave, ident, signal, positive, pair, swap,
                                  adversary, guidance, gains[:,3].mean()]).detach()
