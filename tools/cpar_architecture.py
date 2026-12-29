"""Check an actual selected ground checkpoint against the CPAR Table 1 network."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.osr.rffi_models import CPAR,Block,ComplexConv,ComplexBN,ModReLU
from experiments.osr.cpar_repair import Student,PAPER_ARCHITECTURE


@torch.no_grad()
def verify(selection,weight,source):
    torch.set_num_threads(2)
    arm=selection['arm']
    assert arm in PAPER_ARCHITECTURE
    state=torch.load(weight,map_location='cpu',weights_only=True)
    ref=CPAR().eval()
    student=Student(arm,-.35).eval()
    for model in (ref,student):
        model.load_state_dict(state,strict=True)
    x=torch.from_numpy(np.load(source,allow_pickle=False,mmap_mode='r')[:288].copy())
    kernels=[tuple(m.kernel.shape[1:]) for m in ref.modules() if isinstance(m,ComplexConv)]
    assert kernels==[(24,1,7),(36,24,5),(36,36,5),(36,24,1),(48,36,5),(48,48,5),
                     (48,36,1),(72,48,3),(72,72,3),(72,48,1),(128,72,1)]
    counts={t.__name__:sum(isinstance(m,t) for m in ref.modules()) for t in (Block,ComplexBN,ModReLU)}
    assert counts==dict(Block=3,ComplexBN=10,ModReLU=7)
    h=x
    dims=[]
    for layer in ref.body:
        h=layer(h)
        dims.append([h.size(1)//2,h.size(2)])
    assert dims==[[24,256]]*3+[[24,128],[36,64],[48,32],[72,16],[72,1],[128,1]]
    torch.testing.assert_close(ref(x),student(x),rtol=0,atol=0)
    # Independently apply complex matrix multiplication to the pooled sequence.
    r,i=ref.body[:-1](x).squeeze(-1).chunk(2,1)
    a,b=ref.body[-1].kernel[...,0].unbind()
    linear=torch.complex(r,i)@torch.complex(a,b).T
    z=F.normalize((linear.abs().square()+1e-12).sqrt(),dim=1)
    error=float((ref(x)-z).abs().max())
    assert error<1e-5
    return dict(arm=arm,step=selection['record']['step'],parameters=sum(p.numel() for p in ref.parameters()),
                examples=len(x),strict_load=True,embedding_max_error=0.,complex_linear_max_error=error,
                channels_length=dims,kernels_out_in_length=kernels,**counts)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    choice=json.loads((folder/'choice.json').read_text(encoding='utf-8'))
    result=verify(choice,folder/'cpar'/f"step-{choice['record']['step']}.pt",Path(sys.argv[2]))
    print(json.dumps(result,indent=2))
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
