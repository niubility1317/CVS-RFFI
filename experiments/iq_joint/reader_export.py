"""Read-only source checkpoint export. Run inside the committed N607 experiment environment."""
from contextlib import redirect_stdout
import copy
import io
import sys
import zipfile
import numpy as np
import torch
from torch import nn
import bindings as b
from fit import fine_reader,load,policy
from action_n5 import ActionN5
from action_seeds_run import RUN,SEEDS
from observable_run import WISIG_PARENT
from many import RUN as LORA_PARENT


class Scores(nn.Module):
    def __init__(self,reader,side):
        super().__init__()
        self.reader=reader
        self.side=side

    def forward(self,data):
        return b.forward(self.reader,data,self.side)[0]


def archive(side,stream,device):
    if side not in b.SIDES:
        raise ValueError("Wrong domain")
    policy()
    if side=="wisig":
        import rx_run
        rx_run.bind()
    ref,exact,_=b.get_reader(side)
    parent=b.RUNS/WISIG_PARENT/side/"Z0" if side=="wisig" else b.RUNS/LORA_PARENT/side/"N5"
    bank=b.source_parent(side)/"R0"
    received=np.concatenate([np.load(bank/(v+".npy"),mmap_mode="r",allow_pickle=False)[:3,0] for v in b.VIEWS[1:]])
    y=b.tensor(received)
    record=dict(received=received)
    if side=="lora":
        import e112_recovery as er
        with np.load(b.RUNS/er.SAT/"F"/f"pamf-{er.READER}"/"normalization.npz",allow_pickle=False) as f:
            buf=io.BytesIO()
            np.savez(buf,median=f["median"],scale=f["scale"])
            stream.writestr("lora-stats.npz",buf.getvalue())
    for method in ("AF8","AF9"):
        for draw in "ABC":
            key=method+draw
            folder=b.RUNS/RUN/side/key
            m=b.read(folder/"frozen.json")
            fields=("side","stage","source","parent","seed","reader_seed","target_reads",
                    "U_label_reads","f_updated","student_to_g")
            if tuple(m[x] for x in fields)!=(side,key,str(bank.parent),str(parent),SEEDS[draw],
                    2026092701 if side=="wisig" else 2026092702,0,0,True,method=="AF9"):
                raise ValueError("Unexpected AF checkpoint lineage")
            reader=load(folder/"reader.pt",fine_reader(ref,side)).eval().requires_grad_(False)
            net=load(folder/"final.pt",ActionN5("AF0")).cuda().eval().requires_grad_(False)
            with torch.no_grad():
                z=net(y)
                data=exact(z)
                out=Scores(reader,side)(data)
                record[key+"_iq"]=np.from_dlpack(z.cpu().contiguous())
                record[key+"_features"]=np.from_dlpack(data.cpu().contiguous())
                record[key+"_logits"]=np.from_dlpack(out.cpu().contiguous())
            eager=Scores(copy.deepcopy(reader).to(device),side).eval()
            sample=data[:1].to(device)
            model=torch.jit.trace(eager,sample,check_trace=False)
            with torch.no_grad():
                torch.testing.assert_close(model(sample),eager(sample),atol=1e-5,rtol=2e-5)
            buf=io.BytesIO()
            torch.jit.save(model,buf,_extra_files=dict(side=side,stage=key))
            stream.writestr(f"{key}-{side}-pamf-{device}.pt",buf.getvalue())
            print("PAMF",key,side,flush=True,file=sys.stderr)
    buf=io.BytesIO()
    np.savez(buf,**record)
    stream.writestr(side+"-reference.npz",buf.getvalue())


if __name__=="__main__":
    with redirect_stdout(sys.stderr):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,"w") as zf:
            archive(sys.argv[1],zf,sys.argv[2])
    sys.stdout.buffer.write(buffer.getvalue())
