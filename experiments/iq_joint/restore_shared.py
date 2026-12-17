"""Restore one complex64 IQ packet. Only load execution graphs from a trusted bundle."""
import argparse
from pathlib import Path
import numpy as np
import torch


HOME=Path(__file__).resolve().parent


class Restorer:
    def __init__(self,device=None):
        self.device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device not in ("cpu","cuda"):
            raise ValueError("Choose cpu or cuda")
        self.version=(HOME/"VERSION").read_text(encoding="ascii").strip()
        self.graphs={}
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False

    def _load(self,side,n,role):
        meta={"side":"","length":"","stage":"","backend":""}
        path=HOME/"models"/f"{role}-{side}-{self.device}.pt"
        graph=torch.jit.load(str(path),map_location=self.device,_extra_files=meta).eval()
        anchor="TC1" if self.version.startswith(("TR","FP","HX")) else "PM0"
        if self.version.startswith(("BQ","PR")):
            anchor="TR_ALL"
        expected=(side,str(n),anchor if role=="chart" else self.version,self.device)
        if tuple(meta[k].decode() for k in meta)!=expected:
            raise ValueError("Wrong receiver model or input length")
        return graph

    @torch.inference_mode()
    def __call__(self,packet):
        x=np.asarray(packet)
        if x.ndim!=1 or x.dtype!=np.complex64 or len(x) not in (256,8192) or not np.isfinite(x).all():
            raise ValueError("Expected one finite complex64 vector of length 256 or 8192")
        side="wisig" if len(x)==256 else "lora"
        if side not in self.graphs:
            self.graphs[side]=tuple(self._load(side,len(x),role) for role in ("chart","solver"))
        chart,solver=self.graphs[side]
        t=torch.from_numpy(x.copy()).to(self.device).unsqueeze(0)
        with torch.jit.optimized_execution(False):
            y=solver(*chart(t))[0].cpu().numpy()
        if y.shape!=x.shape or y.dtype!=x.dtype or not np.isfinite(y).all():
            raise FloatingPointError("Invalid reconstructed IQ")
        return y


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"))
    args=parser.parse_args()
    y=Restorer(args.device)(np.load(args.input,allow_pickle=False))
    with args.output.open("xb") as f:
        np.save(f,y,allow_pickle=False)
