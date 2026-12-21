"""Run from a freshly extracted package. Compare CPU replay on both sides."""
import json
import sys
import torch
import numpy as np
from recovery import load_recovery,run

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(2026122192)
out={"python":sys.version.split()[0],"torch":torch.__version__,"numpy":np.__version__}
for s,n in (("wisig",256),("lora",8192)):
    model=load_recovery(s)
    shapes={k:list(p.shape) for k,p in model.named_parameters()}
    if s=="wisig":
        reference=shapes
    else:
        assert shapes==reference
    x=torch.randn(2,n,dtype=torch.complex64)
    y=run(model,x)
    y1=run(model,x[:1])
    assert y.shape==x.shape and torch.isfinite(y).all()
    torch.testing.assert_close(y[:1],y1,atol=.001,rtol=.001)
    out[s]={"parameters":sum(p.numel() for p in model.parameters()),"tensors":len(shapes),
            "shape":list(y.shape),"max_batch_difference":float((y[:1]-y1).abs().max())}
print(json.dumps(out))
