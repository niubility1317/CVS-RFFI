"""Physical channel pruning of both RCA5 temporal conditioning MLPs."""
import torch
from torch import nn

from panel import FIELD_BRIDGE_ARMS as KEYS
from rca5_decision_bridge import DecisionBridge


CONFIG = dict(zip(KEYS,(
    (base,risk,width)
    for base in ("BPD2","BPD5","BPD8","BPD11")
    for risk in (1.2,1.55)
    for width in (72,48,24)
),strict=True))


def group_keys(group):
    if group not in range(8):
        raise ValueError("Unexpected field group")
    return KEYS[group*3:group*3+3]


@torch.no_grad()
def trim(pair,width):
    left,activation,right = pair
    score = left.weight.norm(dim=1)*right.weight.norm(dim=0)
    keep = score.topk(width).indices.sort().values
    a = nn.Linear(left.in_features,width)
    b = nn.Linear(width,right.out_features)
    a.weight.copy_(left.weight[keep])
    a.bias.copy_(left.bias[keep])
    b.weight.copy_(right.weight[:,keep])
    b.bias.copy_(right.bias)
    return nn.Sequential(a,activation,b)


class FieldBridge(DecisionBridge):
    def __init__(self,key,n,weights=None):
        base,risk,width = CONFIG[key]
        super().__init__(base,n)
        if weights is not None:
            self.load_state_dict(weights,strict=True)
        self.source_key = base
        self.response_scale = risk
        self.field.stationary = trim(self.field.stationary,width)
        self.field.innovation = trim(self.field.innovation,width)
        self.eval().requires_grad_(False)


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(CONFIG[key][:2]!=(first.source_key,first.response_scale) or
           (net.source_key,net.response_scale)!=(first.source_key,first.response_scale) or
           net.field.stationary[0].out_features!=CONFIG[key][2] for key,net in models.items()):
        raise ValueError("Shared calls require exactly the same fit and pre-decision strength")
    d = first.prefix(y)
    pre,_ = first.proposal(y,d)
    risk = torch.lerp(d[first.cut],pre,first.response_scale)
    action = first.apply_decision(y,risk)
    return {k:m.field(y,action) for k,m in models.items()}
