"""Run one paired N5 restorer and PAMF classifier without project or dataset files."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from restore import Restorer, VERSIONS, DEFAULT


ROOT=Path(__file__).resolve().parent
LABELS={"wisig":["14-10","14-7","20-15","20-19","6-15","8-20"],
        "lora":[str(i) for i in range(31,41)]}


def lora_features(z,median,scale):
    """E112 input. All eight chirps, six 256-sample blocks and same-domain statistics."""
    from scipy.signal import resample_poly
    packets=z.reshape(-1,8192)
    crop=np.arange(8)[:,None]*1024+12-125+np.arange(1250)
    crop=np.where(crop<0,-crop,crop)
    crop=np.where(crop>=8192,2*8192-2-crop,crop)
    center=resample_poly(packets[:,crop],48,125,axis=-1)[...,48:432]
    norm=np.sqrt(np.mean(np.abs(center)**2,axis=(1,2),keepdims=True))
    if not np.isfinite(norm).all() or (norm<=1e-12).any():
        raise ValueError("Empty LoRa aperture")
    edges=np.arange(8)[:,None]*1024+np.r_[:24,1000:1024]
    parts=np.concatenate((center/norm,packets[:,edges]/norm),axis=-1)
    time=np.r_[12+np.arange(384)*1000/384,:24,1000:1024]*1e-6
    inverse=np.exp(2j*np.pi*125000*(time*time/(2*.001024)-time/2)).astype(np.complex64).conj()
    a=parts.astype(np.complex64,copy=False)*inverse
    c=a[:,:,:384]
    k=np.argmax(abs(np.fft.fft(c,axis=-1)),axis=-1)
    k=((k+192)%384-192)*1000
    lag=36/384000
    phase=(c[:,:,36:]*c[:,:,:-36].conj()).mean(-1)
    hz=k+np.angle(phase*np.exp(-2j*np.pi*k*lag))/(2*np.pi*lag)
    aligned=a*np.exp(-2j*np.pi*hz[:,:,None]*time)
    amp=aligned[:,:,:384].mean(-1)
    if not np.isfinite(amp).all() or (abs(amp)<1e-7).any():
        raise ValueError("Empty LoRa chirp")
    aligned/=amp[:,:,None]
    residual=aligned-1
    avg=residual[:,1:7].mean(1)
    first=residual[:,0]
    tiles=[]
    for v in (first,avg,first-avg):
        for start in (0,176):
            tiles.append(np.concatenate((v[:,384:408],v[:,start:start+208],v[:,408:]),axis=-1))
    block=np.stack(tiles,axis=1)
    data=np.stack((block.real,block.imag),axis=2).astype(np.float32)
    x=np.arcsinh((data-median)/np.maximum(scale,np.median(scale,axis=-1,keepdims=True)))
    rms=np.sqrt(np.mean(np.sum(x*x,axis=2),axis=-1,keepdims=True))
    if not np.isfinite(rms).all() or (rms<1e-7).any():
        raise ValueError("Invalid calibrated LoRa features")
    return (x/rms[:,:,None]).astype(np.float32)


class Identifier:
    def __init__(self,version=DEFAULT,device=None):
        self.restorer=Restorer(device,version=version)
        self.device=self.restorer.device
        self.version=version
        self.readers={}
        self.stats=None

    def prepare(self,packet):
        if packet.size==256:
            return np.stack((packet.real,packet.imag),axis=0)[None]
        if self.stats is None:
            with np.load(ROOT/"lora-stats.npz",allow_pickle=False) as f:
                self.stats=f["median"],f["scale"]
        return lora_features(packet,*self.stats)

    @torch.inference_mode()
    def classify(self,side,features):
        if side not in self.readers:
            tags={"side":"","stage":""}
            path=ROOT/"models"/f"{self.version}-{side}-pamf-{self.device}.pt"
            reader=torch.jit.load(str(path),map_location=self.device,_extra_files=tags).eval()
            if (tags["side"].decode(),tags["stage"].decode())!=(side,self.version):
                raise ValueError("PAMF and restorer mismatch")
            self.readers[side]=reader
        x=torch.from_numpy(np.ascontiguousarray(features)).to(self.device)
        with torch.jit.optimized_execution(False):
            logits=self.readers[side](x)
        if logits.shape!=(1,len(LABELS[side])) or not logits.isfinite().all():
            raise ValueError("Unexpected identity scores")
        return logits[0].cpu().numpy()

    def __call__(self,packet):
        with torch.jit.optimized_execution(False):
            restored=self.restorer(packet)
        side="wisig" if len(restored)==256 else "lora"
        scores=self.classify(side,self.prepare(restored))
        index=int(scores.argmax())
        return dict(version=self.version,side=side,class_index=index,
                    transmitter=LABELS[side][index],logits=scores.tolist()),restored


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--restored",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--version",choices=VERSIONS,default=DEFAULT)
    args=parser.parse_args()
    torch.set_num_threads(2)
    model=Identifier(args.version,args.device)
    result,z=model(np.load(args.input,allow_pickle=False))
    if args.restored:
        with args.restored.open("xb") as f:
            np.save(f,z,allow_pickle=False)
    print(json.dumps(result,allow_nan=False))
