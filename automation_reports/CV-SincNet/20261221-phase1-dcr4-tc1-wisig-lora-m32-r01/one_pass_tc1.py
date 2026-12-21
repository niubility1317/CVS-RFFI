"""Single-pass DCR4+TCA6 construction from SFX5 using only stored U calibration features."""
import json
import torch
import dcr4_front_run as stage
from compact_from_sfx5 import compact


@torch.no_grad()
def build(side):
    model = compact(side)
    cache = torch.load(str(stage.ROOTS["tc"]/side/"source.pt"),map_location="cpu",
                       mmap=True,weights_only=True)
    ids = stage.stage.r.bank.ids_for(side)
    expected = torch.cat([stage.stage.bank.physical_ids(i,ids) for i in range(8)])
    if (cache["side"]!=side or cache["parent"]!="DCR4" or len(cache["x"])!=832
            or not torch.equal(cache["ids"],expected)):
        raise ValueError("Mismatched TC1 input calibration")
    student = stage.d.thin(model,"TCA6",cache["grams"])
    stage.d.project(student,cache["x"],cache["z"])
    return student,cache["y"][:8]


@torch.no_grad()
def verify(side):
    net,y = build(side)
    saved = stage.restore("tc",side,"TCA6","DCR4")
    before,after = saved.state_dict(),net.state_dict()
    assert before.keys()==after.keys()
    diff = {k:float((before[k]-v).abs().max()) for k,v in after.items() if not torch.equal(v,before[k])}
    ref,actual = saved(y),net(y)
    torch.testing.assert_close(ref,actual,atol=1.e-4,rtol=1.e-4)
    return dict(side=side,n=len(y),max_abs_signal_difference=float((ref-actual).abs().max()),
                state_entries=len(before),nonidentical=diff)


if __name__=="__main__":
    print(json.dumps([verify(s) for s in ("lora","wisig")]))
