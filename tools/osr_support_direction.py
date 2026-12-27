"""Registration-only overlap diagnostic. Hold out one position per device for every comparison."""
import numpy as np


def overlap(K,k=5):
    size=K.shape[1]
    n=size//k
    if K.shape!=(6,size,size) or n<2 or n*k!=size or not np.isfinite(K).all():
        raise ValueError('Expected six current registration kernels')
    ix=np.arange(size)
    labels=ix//k
    # Each support acts once as a probe. The bank excludes its position for every device.
    visible=(ix[:,None]%k)!=(ix[None,:]%k)
    same=labels[:,None]==labels
    for field,g in zip(('band','pamf','early','late','phase_amp','phase_complex','joint'),
                       [*K,K.mean(0)],strict=True):
        d=np.maximum(g.diagonal()[:,None]+g.diagonal()-2.*g,0.)
        anchor=np.where(visible&same,d,np.inf).argmin(1)
        other=visible&~same
        sep=d[anchor,:]
        shift=d[ix,anchor]
        # Twice the signed component of q-a along (b-a) divided by ||b-a||.
        if np.any(sep[other]<=1.e-12) or (shift<=1.e-12).any():
            raise ValueError('Coincident points prevent angular diagnostic')
        position=np.divide(shift[:,None]+sep-d,sep,out=np.zeros_like(d),where=other)
        strongest=np.where(other,position,-np.inf).argmax(1)
        closest=np.where(other,sep,np.inf).argmin(1)
        ratio=2.*np.sqrt(shift/sep[ix,closest])
        frac=position[ix,strongest]**2*sep[ix,strongest]/(4.*shift)
        onside=position[ix,strongest]<=1.
        radial=ratio<=1.
        yield dict(n=n,field=field,probes=size,near_anchor_ball=int(radial.sum()),
            closest_plane=int((position[ix,closest]<=1.).sum()),all_planes=int(onside.sum()),
            outside_on_side=int((~radial&onside).sum()),closer_rival=int((~onside).sum()),
            projection_median=float(np.median(position[ix,strongest])),
            orthogonal_median=float(np.median(1.-frac)),ratio_median=float(np.median(ratio)),
            nearest_acc=float((np.where(other,d,np.inf).min(1)>=shift).mean()))


if __name__=='__main__':
    from pathlib import Path
    import sys,json
    from experiments.osr import named_radius
    root=Path(sys.argv[1])
    out=[]
    for n in (6,11,16,26):
        state=named_radius.Membership.load(root/f'state-{n}.npz')
        out.extend(overlap(state.gate.gram))
    print(json.dumps(out,allow_nan=False))
