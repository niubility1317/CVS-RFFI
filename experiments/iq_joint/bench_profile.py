"""Measure batch-one frozen IQ restoration with GPU-resident synthetic packets only."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

import bindings as b
import intervention
import measurement
import spectral
import profile_spectrum
import many
from fit import policy, load


def get_model(root, side, arm):
    if arm == "E1":
        run, constructor = intervention.RUN, intervention.Intervened
    elif arm == "J2":
        run, constructor = spectral.RUN, spectral.SpectralDual
    elif arm in many.ARMS:
        run, constructor = many.RUN, many.Many
    elif arm in profile_spectrum.ARMS:
        run, constructor = profile_spectrum.RUN, profile_spectrum.ProfileDual
    else:
        raise ValueError(arm)
    folder = root/run/side/arm
    meta = b.read(folder/"frozen.json")
    steps = many.LONG_STEPS[side] if arm in many.LONG else intervention.STEPS
    expected = (side,arm,intervention.SEED,steps,6000,(b.PARENT/side).as_posix(),
                (b.RUNS/measurement.RUN/side/"S3").as_posix(),0,0,
                {"wisig":2026092701,"lora":2026092702}[side])
    fields = ("side","stage","seed","steps","base_steps","source","parent",
              "target_reads","U_label_reads","reader_seed")
    if tuple(meta[k] for k in fields) != expected:
        raise ValueError("Incompatible frozen source")
    return load(folder/"final.pt",constructor(arm)).cuda().eval().requires_grad_(False)


@torch.inference_mode()
def benchmark(root, side, arm):
    model = get_model(root,side,arm)
    rng = torch.Generator(device="cuda").manual_seed(110 if side=="wisig" else 270)
    packets = torch.randn(121,1,b.N[side],generator=rng,dtype=torch.complex64,device="cuda").unbind(0)
    fixed = torch.empty_like(packets[0])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for v in packets[:20]:
            fixed.copy_(v)
            model(fixed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = model(fixed)
        err = 0.
        for v in packets[:8]:
            fixed.copy_(v)
            graph.replay()
            ref = model(v)
            torch.testing.assert_close(out,ref,rtol=1e-5,atol=2e-6)
            err = max(err, float((ref-out).abs().max()))
        def timed(replay):
            ms = []
            for v in packets:
                start = time.perf_counter_ns()
                fixed.copy_(v)
                if replay:
                    graph.replay()
                else:
                    model(fixed)
                stream.synchronize()
                ms.append((time.perf_counter_ns()-start)/1e6)
            return np.percentile(ms[20:], [50,95]).tolist()
        eager = timed(False)
        replay = timed(True)
    return dict(arm=arm,side=side,n=b.N[side],batch=1,samples=101,device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),eager_ms=eager,graph_ms=replay,max_abs_error=err)


if __name__=="__main__":
    policy()
    for name in sys.argv[2:]:
        for side in ("wisig","lora"):
            print(json.dumps(benchmark(Path(sys.argv[1]),side,name),allow_nan=False),flush=True)
