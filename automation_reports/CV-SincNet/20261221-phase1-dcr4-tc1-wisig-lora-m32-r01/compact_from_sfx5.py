"""Rebuild DCR4 directly from same-side SFX5 and the frozen source activation moments."""
import json
import torch
import sfx5_guard_run as decision
import sfx5_directions as directions
import sfx5_curves_run as curve

torch.set_num_threads(2)


@torch.no_grad()
def compact(side):
    m = decision.parent(side)
    q = torch.load(str(curve.ROOT/side/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    if side=="wisig":
        import rx_run
        rx_run.bind()
    assigned = decision.r.bank.ids_for(side)
    ids = torch.cat([decision.bank.physical_ids(j,assigned) for j in range(8)])
    if q["side"]!=side or q["parent"]!="DGD0" or not torch.equal(ids,q["ids"]):
        raise ValueError("Inconsistent source calibration")
    decision.d.compress(m,"DCP1")
    directions.inactive(m)
    return curve.d.compress(m,"DCR4",q["gram"])


def verify(side):
    actual = compact(side).state_dict()
    ref = curve.restore(side,"DCR4","DGD0").state_dict()
    assert actual.keys()==ref.keys()
    different = [k for k,v in actual.items() if not torch.equal(v,ref[k])]
    return {"side":side,"state_entries":len(ref),"mismatches":len(different),
            "max_abs_delta":max([0.]+[(actual[k]-ref[k]).abs().max().item() for k in different])}


if __name__=="__main__":
    print(json.dumps([verify(s) for s in ("lora","wisig")]))
