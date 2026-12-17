"""Single native IQ packet in, one restored packet out. No classifier or simulator."""
import argparse
from pathlib import Path
import numpy as np
import torch


MODELS = Path(__file__).resolve().parent/"models"
CANDIDATES = (("N5","Q6","NA13")+tuple(f"UG{i:02}" for i in range(20))
              +tuple(f"FG{i:02}" for i in range(12))+tuple(f"RV{i}" for i in range(6))
              +tuple("JF"+c for c in "DEFGHIJK")+tuple(f"CP{i}" for i in range(4))+tuple(f"WC{i}" for i in range(4))
              +tuple(f"CM{i}" for i in range(4))+tuple(f"CC{i}" for i in range(4))+tuple(f"PM{i}" for i in range(4))
              +tuple(f"RF{i}" for i in range(8))
              +tuple(f"BS{i}" for i in range(10))
              +tuple(f"QS{i}" for i in range(8))
              +tuple(f"PV{i}" for i in range(8))
              +tuple(f"DR{i}" for i in range(1,12))
              +tuple(f"TC{i}" for i in range(1,12))
              +tuple(f"PD{i}" for i in range(4))
              +tuple(f"{prefix}{i}" for prefix in ("O","AF","AX") for i in range(9))
              +tuple(f"AF{i}{suffix}" for i in (8,9) for suffix in "ABC"))
VERSIONS = tuple(v for v in CANDIDATES if (MODELS/f"{v}-wisig-cpu.pt").is_file())
DEFAULT = "N5" if "N5" in VERSIONS else ("AF8A" if "AF8A" in VERSIONS else VERSIONS[0] if len(VERSIONS)==1 else None)


class Restorer:
    def __init__(self, device=None, *, version=DEFAULT):
        if version not in VERSIONS:
            raise ValueError(f"Select a bundled model from {VERSIONS}")
        self.version = version
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device not in ("cpu","cuda"):
            raise ValueError("Select cpu or cuda")
        self._models = {}
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    @torch.inference_mode()
    def __call__(self, packet):
        x = np.asarray(packet)
        if x.ndim!=1 or x.dtype!=np.complex64 or len(x) not in (256,8192):
            raise ValueError("Expected one complex64 vector: WiSig 256 or LoRa 8192")
        if not np.isfinite(x).all():
            raise ValueError("Input contains nonfinite IQ")
        side = {256:"wisig",8192:"lora"}[len(x)]
        if side not in self._models:
            path = MODELS/f"{self.version}-{side}-{self.device}.pt"
            tags = {"side":"","length":"","stage":"","backend":""}
            net = torch.jit.load(str(path),map_location=self.device,_extra_files=tags)
            if tuple(tags[k].decode() for k in tags)!=(side,str(len(x)),self.version,self.device):
                raise ValueError("Mismatched model or IQ format")
            self._models[side] = net.eval()
        tensor = torch.from_numpy(x.copy()).to(self.device)
        output = self._models[side](tensor.unsqueeze(0))[0].cpu().numpy()
        if output.shape!=x.shape or output.dtype!=x.dtype or not np.isfinite(output).all():
            raise FloatingPointError("Invalid restoration")
        return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--version",choices=VERSIONS,default=DEFAULT)
    args = parser.parse_args()
    restored = Restorer(args.device,version=args.version)(np.load(args.input,allow_pickle=False))
    with args.output.open("xb") as dest:
        np.save(dest,restored,allow_pickle=False)
