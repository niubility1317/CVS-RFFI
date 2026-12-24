"""Post-freeze source diagnosis: separate a global complex angle from residual error."""
import json
import numpy as np
import torch
import bindings as b
import band_repair_run as dev
from phase_projection import phases
from band_repair import rms
import rx_run


def tensor(a):
    return torch.frombuffer(bytearray(a.tobytes()),dtype=torch.complex64).reshape(a.shape)


@torch.inference_mode()
def study(side):
    n = b.N[side]
    ids = b.held_ids(side)
    rx = b.roles(side,"U_s")[1][ids]
    index = np.concatenate([np.flatnonzero(rx==r)[:10] for r in np.unique(rx)])
    if len(index)!=50 or len(set(index))!=50:
        raise ValueError("Unexpected receiver population")
    net = dev.backbone(side,"BTL1").eval()
    records = []
    for v in b.VIEWS[1:]:
        packet = np.load(b.source_parent(side)/"R0"/(v+".npy"),mmap_mode="r",allow_pickle=False)
        y = tensor(packet[index,0])
        terms = torch.cat([phases(net,t,4) for t in y.split(10)])
        z = terms[:,0]
        scale = rms(z).flatten()
        for j,angle in enumerate((180,90,270),1):
            other = terms[:,j]
            cross = (z*other.conj()).mean(1,True)
            aligned = other*cross/cross.abs().clamp_min(1.e-12)
            # Terms are already rotated back to the observation coordinates.
            native = other*(1j**(angle//90))
            def rel(t):
                return (t-z).abs().square().mean(1).sqrt()/scale
            before,after,original = rel(other),rel(aligned),rel(native)
            share = (before.square()-after.square()).clamp_min(0.)
            corr = cross.abs().flatten()/(scale*rms(other).flatten())
            if not (before.isfinite().all() and after.isfinite().all() and (after<=before+.0001).all()):
                raise ValueError("Invalid phase decomposition")
            for r in np.unique(rx):
                mask = torch.tensor((rx[index]==r).tolist())
                records.append(dict(side=side,rx=int(r),view=v,angle=angle,n=int(mask.sum()),
                    undo_rms=float(before[mask].mean()),native_rms=float(original[mask].mean()),
                    after_rms=float(after[mask].mean()),coherence=float(corr[mask].mean()),
                    total_power=float(before[mask].square().sum()),phase_power=float(share[mask].sum()),
                    residual_power=float(after[mask].square().sum()),
                    undo_better=int((before[mask]<original[mask]).sum())))
    return records


if __name__=="__main__":
    torch.set_num_threads(2)
    # LoRa uses the original paired bank. Bind the corrected WiSig bank last.
    result = study("lora")
    rx_run.bind()
    print(json.dumps(result+study("wisig")))
