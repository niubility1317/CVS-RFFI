"""Count linear, folded linear and convolution MACs, including shared delta paths."""
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0,sys.argv[1])
from rca5_delta import Delta, PLANS, source
from fit import load
from lcf_prune_run import cost
from rca5_delta_run import stats, d


@torch.no_grad()
def measure(side,n,archive):
    x = torch.randn(1,n,dtype=torch.complex64)
    model = load(archive/(side+"-RCA5.pt"),source.build("RCA5","ECA3",n))
    reference = cost(model,x)
    basis = {}
    for k in ("RAD0","RAD19"):
        # Obtain only tensor sizes. Reference and low-rank values do not affect call counts.
        import copy
        probe = d.compress(copy.deepcopy(model),k)
        counts = dict(main=0,first=0,second=0,tc=0)
        def record(m,args,y):
            width,inputs = m.common.weight.shape[:2]
            samples = y.numel()//width
            counts["main"] += samples*width*inputs
            branch = ("first" if inputs==480 else "second") if width==96 else "tc"
            counts[branch] += samples*(inputs+width)
        hooks=[]
        for block in probe.modules():
            if isinstance(block,Delta):
                block.up.zero_()
                block.down.zero_()
                hooks.append(block.register_forward_hook(record))
        raw = cost(probe,x)
        for h in hooks:
            h.remove()
        assert raw+counts["main"]==reference
        basis[bool(PLANS[k][1])] = (raw,counts)
    rows = []
    for key,(r,t) in PLANS.items():
        raw,c = basis[bool(t)]
        increment = r*c["first"]+max(1,r//2)*c["second"]+t*c["tc"]
        rows.append(dict(side=side,key=key,raw_module_MACs=raw,shared_MACs=c["main"],
                    delta_MACs=increment,RCA5_MACs=reference,adjusted_MACs=reference+increment))
    return rows


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(2026122194)
    rows = []
    for s,n in (("wisig",256),("lora",8192)):
        rows.extend(measure(s,n,Path(sys.argv[2])))
    with Path(__file__).with_name("matrix_costs.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(rows[0],rows[-1])
