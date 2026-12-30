"""Cycle 11. Cross-RX relations are training targets, never deployment inputs."""
import torch
from torch.nn import functional as F


def relations(h, tx, rx):
    # Physical packet order: raw clean followed by three replays.
    from common import check, K, SIDE
    from stacked import A
    n, a, d = h.shape
    check(n == 4*len(tx) and a == A and len(rx) == len(tx), "misaligned source views")
    labeled = tx >= 0
    i = torch.where(labeled)[0]
    check(len(i) == 4 and (tx[i] < K[SIDE]).all() and (tx[~labeled] == -1).all(),
          "invalid L/U identity contract")
    cross = rx[i,None] != rx[None,i]
    same = tx[i,None] == tx[None,i]
    pos, other = cross & same, cross & ~same
    check((pos.sum(1) == 1).all() and (other.sum(1) == 1).all() and
          (same.sum(1) == 2).all(), "missing cross receiver L pair")
    u = F.normalize(h.float(), dim=-1).reshape(len(tx),4,a,d)
    clean = u[:,0,1]
    # Each of the two labeled TXs alternates as a withheld identity relative to the other.
    positive = clean[i[pos.long().argmax(1)]]
    foreign = clean[i[other.long().argmax(1)]]
    out = u.new_zeros((len(tx),4,a,3))
    out[i,:,:,0] = (1-(u[i]*positive[:,None,None]).sum(-1)).clamp(0,2)
    # Only penalize moving closer to the other TX than its distance from the clean reference.
    out[i,:,:,1] = ((u[i]-clean[i,None,None])*foreign[:,None,None]).sum(-1).relu()
    # IQ-only self fidelity and stability across the three corruptions of this one packet.
    own = (1-(u*clean[:,None,None]).sum(-1)).clamp(0,2)
    mean = u[:,1:].mean(1,keepdim=True)
    dispersion = (u-mean).square().sum(-1)*.5
    out[:,:,:,2] = own + .5*dispersion
    return out.flatten(0,1)


def ranking_loss(arm, scores, aux, weights):
    from feature_ranking import pair_loss
    correct, match, intrusion, stability = aux.unbind(-1)
    labeled = (weights == 1.).float()
    def better(cost, mask):
        return pair_loss("FEATURE", scores, torch.stack((correct,cost),-1), mask)
    base = pair_loss("RANK", scores, aux[:,:,:2], weights)
    if arm == "RANK":
        return base
    if arm not in ("MATCH","OPEN","BOTH","STABLE","WAVE"):
        raise ValueError("unknown source objective")
    loss = base
    if arm != "OPEN":
        loss = loss + .5*better(match,labeled)
    if arm != "MATCH":
        loss = loss + .5*better(intrusion,labeled)
    if arm in ("STABLE","WAVE"):
        loss = loss + .5*better(stability,weights)
    return loss


def proxy_stats(known_distance, correct, unknown_distance):
    """Tie-aware AUROC and OSCR. A smaller distance favors known acceptance."""
    unknown = unknown_distance.contiguous().sort().values
    known = known_distance.contiguous()
    lo = torch.searchsorted(unknown,known)
    hi = torch.searchsorted(unknown,known,right=True)
    area = 1.-.5*(lo+hi).float()/len(unknown)
    limit = unknown[len(unknown)//20]
    return dict(proxy_auc=float(area.mean()),proxy_oscr=float((area*correct).mean()),
                proxy_far=float((unknown<limit).float().mean()),
                proxy_car=float((correct & (known<limit)).float().mean()))
