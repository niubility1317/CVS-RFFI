"""Build fixed batch-one CPU and CUDA inference archives from the U3 run."""
import shutil
import sys
from pathlib import Path
import torch
import bindings as b
from fit import policy,load
from medium import RUN,model,STEPS


def export_bundle(root):
    policy()
    out = root/RUN/"U3"
    (out/"models").mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("restore_u3.py"),out/"restore_u3.py")
    for side in b.SIDES:
        folder = root/RUN/side/"U3"
        meta = b.read(folder/"frozen.json")
        if (meta["side"],meta["stage"],meta["seed"],meta["source"],
                meta["reader_seed"],meta["steps"],meta["U_label_reads"],meta["target_reads"])!=(
                side,"U3",2026121561,(b.PARENT/side).as_posix(),
                2026092701 if side=="wisig" else 2026092702,STEPS[side],0,0):
            raise ValueError("Incorrect U3 provenance")
        n = b.N[side]
        for dev in ("cpu","cuda"):
            net = load(folder/"final.pt",model("U3")).eval().requires_grad_(False).to(dev)
            example = torch.randn(1,n,dtype=torch.complex64,device=dev)
            traced = torch.jit.freeze(torch.jit.trace(net,example,check_trace=False))
            path = out/"models"/f"{side}-{dev}.pt"
            traced.save(str(path),_extra_files=dict(side=side,length=str(n),stage="U3",backend=dev))
            print("EXPORTED",side,dev,path.stat().st_size,flush=True)


if __name__=="__main__":
    export_bundle(Path(sys.argv[1]))
