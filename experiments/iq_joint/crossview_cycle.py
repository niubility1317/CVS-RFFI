"""Pair two propagation conditions of the same physical packet for the RPA loss."""
import torch
import peer_cycle as peer
import cycle_field as base
from ramp_field import match, FIELDS, PARENT, align, parts, rms
from peer_cycle import grouped,cmx
from panel import CROSS_VIEW_ARMS as KEYS

CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))


def group_keys(g):
    if g not in (0,1):
        raise ValueError("Unknown cross-channel fit")
    return KEYS[g+2],KEYS[g]


def shift_pairs(ix,pack,epoch,shard):
    a = ix[:24]
    if (ix.shape!=(52,) or pack.shape!=(52,) or not torch.equal(ix[24:48],a+1800)
            or not torch.equal(pack[:48],(a//6).repeat(2)) or not torch.equal(ix[48:]-3600,pack[48:])):
        raise ValueError("Incorrect R148 packet pair order")
    shift = 1+(epoch+shard)%5
    other = 1800+6*(a//6)+(a%6+shift)%6
    return torch.cat((a,other,ix[-4:]))


def route(a,b,clean,anchor):
    # Only the pair term is routed. All individual physics and recognition terms stay active.
    match_a,match_b = (clean.argmax(1)==anchor.argmax(1)).chunk(2)
    use_a = (match_a & ~match_b)[:,None]
    use_b = (match_b & ~match_a)[:,None]
    return torch.where(use_a,a.detach(),a),torch.where(use_b,b.detach(),b)


class Recovery(peer.Recovery):
    recipes = CONFIG

    def build_field(self,n):
        return base.Field(n)


def objective(net,*args):
    return base.objective(net,*args,carrier_fit=match,pair_route=route if CONFIG[net.key][0] else None)
