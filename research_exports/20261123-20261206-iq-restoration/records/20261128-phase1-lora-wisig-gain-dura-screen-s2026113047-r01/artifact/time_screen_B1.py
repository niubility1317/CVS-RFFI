import json,os,sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
base=Path.cwd()
run,dataset=sys.argv[1:]
release=base/'releases'/f'{run}-release'
sys.path.insert(0,str(release))
from experiments.pamf_lora_main import gain_dura_screen as lab
lab.numerical_policy()
rt=lab.read(release/'runtime.json')
root=Path(rt['run_root'])
assert lab.read(base/'runs'/(run.removesuffix('r01')+'r02')/'state.json')['status']=='ANALYZED'
device=lab.DEV

def measure(recoveries,score):
    timing={name:[] for name in recoveries}
    for epoch in range(36):
        order=list(recoveries)
        if epoch%2:
            order.reverse()
        for name in order:
            t=perf_counter()
            z=recoveries[name]()
            score(z)
            torch.cuda.synchronize()
            if epoch>=8:
                timing[name].append(1000*(perf_counter()-t))
    return {k:dict(median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95))) for k,v in timing.items()}

@torch.no_grad()
def lora():
    config=lab.read(Path(rt['lora_ref'])/'runtime.json')
    w24=Path(config['w24_release_root'])
    sys.path.insert(0,str(w24))
    lab.archive_replay(rt).archive_imports(config,extra=(w24,))
    from experiments.pamf_lora_main import w24_joint_pamf as joint, w24_native_training as native
    source=Path(config['source_root'])
    contract,reader,_,_=joint.boot(config,device)
    branch=native.PHASE_ARMS[0]
    gain=native.task_model(None,device)
    gain.core.innovation=native.spectral_innovation(branch,device)
    native.load_stage(Path(config['run_root']),branch,contract,gain.core,device)
    gain.eval().requires_grad_(False)
    dura=native.dura_model(base/'runs'/native.DURA_RUN,contract,device).eval().requires_grad_(False)
    sample=joint.source_role(source,contract,'U_s')[0][0]
    iq=np.stack([joint.source_receive('practical_low_urban',(0,joint.SOURCE[0],sample))])
    y=lab.tensor(iq.view(np.float32),device).view(torch.complex64)
    scale=lab.capture_scale(y)
    received=lab.pair(y/scale)
    def prior():
        coarse,action,variance=dura.estimate(received)
        z=lab.complex_iq(dura.unroll(received,coarse,action,variance))
        return z,action,variance
    def fused():
        p,action,v=prior()
        return scale*lab.fuse(y/scale,gain(y)/scale,p,action,v)
    n1,n2=(sum(p.numel() for p in m.parameters()) for m in (dura,gain.core))
    return dict(parameters=dict(dura=n1,real_gain=n2,fusion=n1+n2),
        timing=measure(dict(direct=lambda:y,dura=lambda:scale*prior()[0],real_gain=lambda:gain(y),fusion=fused),
                       lambda z:lab.classify_lora(joint,reader,z)))

@torch.no_grad()
def wifi():
    original,cfg=lab.wifi_context(rt)
    model=lab.WiSigRealGain().to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(root/'wisig'/'real_gain.pt',map_location=device,weights_only=True))
    reader=original.tri.reader_factory(cfg).eval().requires_grad_(False)
    engine=original.tri.core.original_r69(Path(cfg['parent_root']))
    samples,_,rows=original.core.source_iq(Path(cfg['source_root']))
    iq=lab.tensor(samples[rows[:1]],device)
    y=lab.complex_iq(iq)
    def dura():
        return lab.complex_iq(engine(iq)[0])
    def fused():
        _,action,v=engine.pipeline.model.estimate_context(iq)
        return lab.fuse(y,dura(),model(y)[-1],action,v)
    n=sum(p.numel() for p in model.parameters())
    return dict(parameters=dict(dura=266951,real_gain=n,fusion=266951+n),
        timing=measure(dict(direct=lambda:y,dura=dura,real_gain=lambda:model(y)[-1],fusion=fused),
                       lambda z:original.classify(reader,z)))

out=lora() if dataset=='lora' else wifi()
print(json.dumps(dict(dataset=dataset,device=torch.cuda.get_device_name(),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        input='legal source U_s (LoRa uses source low urban, WiSig original source capture)',target_reads=0,
        warmups=8,repeats=28,scope='GPU-resident B1, end-to-end including the original reader',**out)))

