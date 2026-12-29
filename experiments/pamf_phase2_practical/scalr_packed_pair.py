"""Pack the eight rotations of both representations of one observation into one PAMF call."""
from time import perf_counter
import numpy as np

from . import phase_orbit
from .fast_transfer import to_numpy,to_tensor
from .io import require
from .scalr_single_packet import Frontend
from .scalr_dual import restore


def paired_readout(reader,received,recovered,device='cuda:0'):
    """The leading network dimension is (phase, route), never independent packets."""
    import torch
    from experiments.osr import six_response as layers
    if any(x.shape!=(1,2,256) or x.dtype!=np.float32 or not np.isfinite(x).all()
           for x in (received,recovered)):
        raise ValueError('Only a single paired IQ observation is permitted')
    iq=np.concatenate((received,recovered))
    rotations=np.concatenate([phase_orbit.rotate_eighth(iq,i) for i in range(8)])
    grid=reader.core.id_backbone
    times,amps=[],[]
    a=grid.t1.register_forward_hook(lambda module,args,out:times.append(out))
    b=grid.pa_b2.register_forward_hook(lambda module,args,out:amps.append(out))
    try:
        with torch.inference_mode():
            f,logits=phase_orbit.capture(reader,to_tensor(rotations,device,np.float32))
            require(len(times)==len(amps)==1,'Repeated or missing branch response')
            hidden=layers.patch.combined(times[0],amps[0]).reshape(8,2,-1)
            extra=to_numpy(layers.reduce_views(hidden),np.float32)
            heads=to_numpy(logits.reshape(8,2,-1)[::2].transpose(0,1).contiguous(),np.float32)
            output={k:to_numpy(v.reshape(8,2,-1),np.float32) for k,v in f.items()}
    finally:
        a.remove()
        b.remove()
    require(extra.shape==(2,layers.branch.WIDTH+3*layers.WIDTH) and np.isfinite(extra).all(),
            'Unexpected identity-verification features')
    fft=phase_orbit.fft96(iq)
    phases=[dict({k:x[i] for k,x in output.items()},fft=fft) for i in range(8)]
    summary=dict(phase_orbit.ensemble_moments(phases),teacher_phase_logits=heads)
    return tuple(({k:x[j:j+1] for k,x in summary.items()},extra[j:j+1]) for j in (0,1))


class PhaseFrontend(Frontend):
    """Single-packet extractor. Optional matched serial timing is for evaluation only."""

    def timed(self,received,*,reference=False,serial_first=False):
        start=perf_counter()
        require(received.shape==(2,256) and received.dtype==np.float32 and np.isfinite(received).all(),
                'Expected one aligned WiSig recording')
        iq=received[None]
        rec=restore(self.net,iq,1)
        recovery=perf_counter()-start

        def read(packed):
            tick=perf_counter()
            pair=paired_readout(self.reader,iq,rec) if packed else None
            result=self.project_pair(iq,rec,pair)
            return result,perf_counter()-tick

        if reference and serial_first:
            check,elapsed=read(False)
        value,used=read(True)
        if reference and not serial_first:
            check,elapsed=read(False)
        diag=dict(recovery=recovery,packed=used)
        if reference:
            gap=0.
            for a,b in zip(check[0],value[0],strict=True):
                require(a.keys()==b.keys(),'Different SCALR fields')
                for k,x in a.items():
                    gap=max(gap,relative(x,b[k]))
            diag.update(serial=elapsed,mapped=gap,
                        verifier=max(relative(a,b) for a,b in zip(check[1],value[1],strict=True)))
        return value,diag

    def extract(self,received):
        return self.timed(received)[0]


def relative(a,b):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            'Different or nonfinite feature columns')
    dtype=np.result_type(a,b,np.float64)
    first,second=np.asarray(a,dtype=dtype),np.asarray(b,dtype=dtype)
    return float(np.linalg.norm(first-second)/max(1.,np.linalg.norm(first)))
