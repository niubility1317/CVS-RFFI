from pathlib import Path
import sys,json,csv
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,sys.argv[1])
sys.path.insert(0,str(here))
from recovery import load_recovery, DEPTH
import sfx5_progressive as p
from sfx5_observation import Observer

@torch.no_grad()
def compare(folder,side,key):
    path=folder/side/(key+".pt")
    model=load_recovery(side,key,folder)
    source=Observer(key) if key.startswith("OMD") else p.skeleton(key)
    source.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    source.eval()
    n=256 if side=="wisig" else 8192
    g=torch.Generator().manual_seed(2026122188)
    y=torch.randn(3,n,generator=g,dtype=torch.complex64)
    ref=source(y)
    got=model(y)
    torch.testing.assert_close(got,ref,atol=0,rtol=0)
    torch.testing.assert_close(model(y[:1]),got[:1],atol=.001,rtol=.001)
    params=sum(p.numel() for p in model.parameters())
    scalars=sum(v.numel()*(2 if v.is_complex() else 1) for v in model.state_dict().values())
    assert 0<params<=scalars<1000000
    return dict(side=side,key=key,parameters=params,real_scalars=scalars,
                bytes=path.stat().st_size,max_abs_error=float((ref-got).abs().max()))

if __name__=="__main__":
    torch.set_num_threads(2)
    folder=Path(sys.argv[2])
    selected=sys.argv[3:] or [s+'-'+k for s in ('wisig','lora') for k in DEPTH]
    rows=[compare(folder,*tag.split('-')) for tag in selected]
    print(json.dumps(rows))
