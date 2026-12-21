"""Load a standalone frozen recovery state. Use run() on native complex IQ."""
from pathlib import Path
import json
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"model"))
from sfx5_guard import skeleton
from sfx5_directions import build


def load_recovery(side,device="cpu"):
    cfg=json.loads((HERE/"model.json").read_text(encoding="utf-8"))
    n={"wisig":256,"lora":8192}[side]
    k=cfg["key"]
    if k.startswith("DCP"):
        net=skeleton(k,n)
    elif k.startswith("DGD"):
        net=build(cfg["parent_key"],k,n)
    elif k.startswith("DCR"):
        from sfx5_curves import build as build_curve
        net=build_curve(cfg["parent_key"],k,n)
    else:
        raise ValueError(k)
    weights=torch.load(HERE/(side+"-"+k+".pt"),map_location="cpu",weights_only=True)
    net.load_state_dict(weights,strict=True)
    if sum(p.numel() for p in net.parameters())!=cfg["parameters"]:
        raise ValueError("Inconsistent parameter count")
    return net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def run(model,y):
    if y.dtype!=torch.complex64 or y.ndim!=2 or y.size(1)!=model.n:
        raise ValueError(f"Expected complex64 native IQ [batch, {model.n}]")
    return model(y)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for side,n in (("wisig",256),("lora",8192)):
        model=load_recovery(side)
        y=torch.randn(2,n,dtype=torch.complex64)
        restored=run(model,y)
        assert torch.isfinite(restored).all() and restored.shape==y.shape
        torch.testing.assert_close(restored[:1],run(model,y[:1]),atol=.001,rtol=.001)
        print(side,sum(p.numel() for p in model.parameters()),tuple(restored.shape))
