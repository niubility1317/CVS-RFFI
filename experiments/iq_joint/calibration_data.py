"""Stream source-only IQ from the two registered banks. CLI writes a single .npy on stdout."""
import io
import sys
from pathlib import Path
import numpy as np


def selected_ids(side,nl,nu):
    rng = np.random.default_rng([2026121591,int(side=="lora")])
    return np.r_[np.sort(rng.choice(nl,512,replace=False)),nl+np.sort(rng.choice(nu,1536,replace=False))]


def stream(side,project):
    nl,nu,n = {"wisig":(6300,56400,256),"lora":(2800,24900,8192)}[side]
    src = project/"runs"/"20261214-phase1-iq-joint-r0369-wisig-lora-s2026122611-r02"/side
    saved = project/"runs"/"20261215-phase1-iq-many-wisig-lora-m10-r17"/side
    import json
    first = json.loads((src/"pairs.json").read_text())
    second = json.loads((saved/"many.json").read_text())
    if (first["side"],first["L"],first["U"],first["views"],first["held"],first["seed"])!=(
            side,nl,nu,2,300,2026122611):
        raise ValueError("Unexpected paired source")
    if (second["side"],second["source"],second["views"],second["seed"])!=(side,str(src),12,2026121561):
        raise ValueError("Unexpected expansion")
    if any(m[k]!=0 for m in (first,second) for k in ("target_reads","U_label_reads")):
        raise ValueError("Ineligible source")
    bank = np.load(src/"pairs.npy",mmap_mode="r",allow_pickle=False)
    extra = np.load(saved/"many.npy",mmap_mode="r",allow_pickle=False)
    if bank.shape!=(nl+nu,5,n) or extra.shape!=(nl+nu,5,2,2,n):
        raise ValueError("Inconsistent bank geometry")
    ids = selected_ids(side,nl,nu)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header,dict(descr="<c8",fortran_order=False,shape=(len(ids),25,n)))
    sys.stdout.buffer.write(header.getvalue())
    for i in range(0,len(ids),16):
        batch = ids[i:i+16]
        data = np.concatenate([bank[batch],extra[batch].reshape(len(batch),20,n)],1)
        if data.dtype!=np.complex64 or not np.isfinite(data).all():
            raise ValueError("Invalid source packet")
        sys.stdout.buffer.write(data.tobytes())


if __name__=="__main__":
    stream(sys.argv[1],Path(sys.argv[2]))
