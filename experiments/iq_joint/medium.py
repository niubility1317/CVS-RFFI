"""Medium schedule: full coverage of all six environments once per training packet."""
import numpy as np
from many import Many, Pyramid, Balanced, LONG_STEPS
from stagewise import local_risk
from intervention import intervention_loss
from panel import MEDIUM_ARMS as ARMS

RUN = "20261215-phase1-iq-medium-wisig-lora-m8-r25"
STEPS = {k:n//2 for k,n in LONG_STEPS.items()}


class SixScenes(Balanced):
    def coverage(self):
        result = super().coverage()
        anchors = np.flatnonzero(np.arange(len(self.mates))<self.mates)
        for role,ids in (("L",anchors[anchors<self.nL]),("U",anchors[anchors>=self.nL])):
            # Slot numbers cycle by one at each non-clean use; slot modulo 3 is elevation.
            seen = np.minimum(self.counts[ids],3).sum(1)
            result[role].update(six_scenes=int(2*(seen==6).sum()),min_scenes=int(seen.min()))
        return result

    def validate_coverage(self,coverage):
        if self.rounds!=6 or any(v["six_scenes"]!=v["packets"] for v in coverage.values()):
            raise RuntimeError("Missing scene in the medium schedule")


def model(key):
    if key not in ARMS:
        raise ValueError(key)
    net = Many("N5" if key=="U2" else "N4")
    if key in ("U3","U4"):
        net.context.kernel = Pyramid(net.context.kernel,mid=64,deep=128)
    return net


def loss(net,key,ref,project,x,y,s,offset,side):
    return intervention_loss(net,"E1",ref,project,x,y,s,offset,side,
                             measurement_penalty=local_risk if key=="U4" else None)
