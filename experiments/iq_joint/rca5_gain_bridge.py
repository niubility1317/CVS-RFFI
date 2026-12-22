"""Fixed inference gains for all four RCA5 decision bridge fits, with no training."""
import torch

import rca5_decision_bridge as prior
from panel import BRIDGE_GAIN_ARMS as KEYS


CONFIG = dict(zip(KEYS,(
    (base,first,second)
    for base in ("BPD2","BPD5","BPD8","BPD11")
    for first in (1.20,1.55)
    for second in (.6,1.,1.4)
),strict=True))


def group_keys(group):
    if group not in range(8):
        raise ValueError("Unknown fixed-gain group")
    return KEYS[group*3:group*3+3]


class GainBridge(prior.DecisionBridge):
    def __init__(self,key,n):
        base,first,second = CONFIG[key]
        super().__init__(base,n)
        self.source_key = base
        self.response_scale = first
        self.decision_scale = second

    def signals(self,y,data):
        pre,h = self.proposal(y,data)
        risk = torch.lerp(data[self.cut],pre,self.response_scale)
        return risk,self.apply_decision(y,risk),h

    def finish(self,y,data):
        risk,decision,h = self.signals(y,data)
        z = torch.lerp(risk,decision,self.decision_scale)
        return self.field(y,z),z,h

    @torch.no_grad()
    def grouped(self,y,keys):
        # Identical weights, inputs and risk amplitude within a group.
        if any(CONFIG[k][:2]!=(self.source_key,self.response_scale) for k in keys):
            raise ValueError("Mismatched risk strength")
        risk,decision,_ = self.signals(y,self.prefix(y))
        return {k:self.field(y,torch.lerp(risk,decision,CONFIG[k][2])) for k in keys}
