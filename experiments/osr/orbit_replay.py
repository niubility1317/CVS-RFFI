"""Replay the same eight frozen PAMF calls. No query is pooled across packets or stored in the bank."""
import numpy as np
from experiments.pamf_phase2_practical import phase_orbit as orbit
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from experiments.pamf_phase2_practical.io import require
from . import six_response as six,local_activation as patch

ENGINE="captured_c8_v1"
KEYS=("z_id","t_emb","f_emb","pa_local","sig_views")
WIDTHS=(160,160,160,160,336)


def phases(x):
    return np.stack([orbit.rotate_eighth(x,i) for i in range(8)])


def forward(reader,blocks):
    """Shape-identical forwards. Perform numerical checks after the single host copy."""
    import torch
    net=reader.core.id_backbone
    latents,descriptors,times,pa=[],[],[],[]
    with net.register_forward_hook(lambda m,args,out:latents.append(out)), \
         reader.sequence_pool.output_projection.register_forward_pre_hook(lambda m,args:descriptors.append(args[0])), \
         net.t1.register_forward_hook(lambda m,args,out:times.append(out)), \
         net.pa_b2.register_forward_hook(lambda m,args,out:pa.append(out)):
        outputs=[]
        for i in range(8):
            z=reader.features(blocks[i])
            require(all(len(group)==i+1 for group in (latents,descriptors,times,pa)),
                    "Expected all frozen PAMF branch hooks")
            row=[z]+[latents[i][k] for k in KEYS[1:4]]+[descriptors[i]]
            require(all(x.shape==(len(z),width) for x,width in zip(row,WIDTHS,strict=True)),
                    "Unexpected PAMF width")
            logits=reader.classify_features(z)
            require(logits.shape==(len(z),6),"Expected six original logits")
            outputs.append(torch.cat([*row,logits],dim=1))
    stack=torch.stack([patch.combined(x,y) for x,y in zip(times,pa,strict=True)])
    return torch.stack(outputs),six.reduce_views(stack)


def decode(iq,values,extra):
    require(values.shape==(8,len(iq),sum(WIDTHS)+6) and np.isfinite(values).all() and
            extra.shape==(len(iq),six.branch.WIDTH+3*six.WIDTH) and np.isfinite(extra).all(),
            "Unexpected replay output")
    blocks=np.split(values,np.cumsum(WIDTHS),axis=2)
    fft=orbit.fft96(iq)
    all_phases=[dict(zip(KEYS,[z[i] for z in blocks[:-1]],strict=True),fft=fft) for i in range(8)]
    teacher=np.stack([blocks[-1][i] for i in (0,2,4,6)],axis=1)
    return dict(orbit.ensemble_moments(all_phases),teacher_phase_logits=teacher),extra


class Graph:
    """One reader, one shape, single-caller replay. Only the static GPU buffers are reused."""
    def __init__(self,reader,sample):
        import torch
        require(not reader.training and sample.is_cuda,"Need a frozen CUDA reader")
        self.reader=reader
        self.static=sample.clone()
        stream=torch.cuda.Stream(device=sample.device)
        current=torch.cuda.current_stream(sample.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward(reader,self.static)
        current.wait_stream(stream)
        self.plan=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.plan,stream=stream):
            self.output=forward(reader,self.static)

    def __call__(self,tensor):
        require(tensor.shape==self.static.shape and tensor.device==self.static.device
                and tensor.dtype==self.static.dtype,"Wrong graph input")
        self.static.copy_(tensor)
        self.plan.replay()
        return tuple(to_numpy(v,np.float32) for v in self.output)


class Encoder:
    def __init__(self):
        self.graphs={}

    def __call__(self,reader,iq,device,batch):
        import torch
        require(batch==64 and (len(iq)==1 or len(iq)>0 and len(iq)%batch==0),
                "Graph supports B1 and exact B64 blocks")
        encoded,values=[],[]
        with torch.inference_mode():
            for j in range(0,len(iq),batch):
                x=iq[j:j+batch]
                tensor=to_tensor(phases(x),device,np.float32)
                if len(x) not in self.graphs:
                    self.graphs[len(x)]=Graph(reader,tensor)
                graph=self.graphs[len(x)]
                require(graph.reader is reader,"Cannot reuse a graph for another reader")
                features,extra=decode(x,*graph(tensor))
                encoded.append(features)
                values.append(extra)
        return {k:np.concatenate([row[k] for row in encoded]) for k in encoded[0]},np.concatenate(values)


def compare(a,b):
    f,g,x,u=a
    h,j,y,v=b
    require(set(u)==set(v),"R88 input keys changed")
    diffs=[]
    for old,new in [(f,h),(g,j),(x,y),*((u[k],v[k]) for k in u)]:
        require(old.shape==new.shape and np.isfinite(old).all() and np.isfinite(new).all(),
                "Invalid readout shape or value")
        diffs.append(float(np.max(np.abs(old-new))))
    require(max(diffs)<1.e-7,"Graph changed a frozen feature")
    return max(diffs)
