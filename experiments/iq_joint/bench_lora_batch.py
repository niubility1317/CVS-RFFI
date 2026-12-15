"""Time U3 source-only optimization. No target data or output weights."""
import json
import time
import torch
import bindings as b
from fit import policy
from capture_step import CapturedStep
from paired_medium_run import recipe
from refine_run import training_bank, init


def bench(batch_size):
    side, arm = "lora","F13"
    cfg = recipe(side,arm,training=True)
    src,_ = cfg.parent(side)
    bank = training_bank(side,src)
    ref,_,project = b.get_reader(side)
    net = init(side,arm,cfg,bank)
    opt = torch.optim.AdamW(net.optimizer_groups(),lr=.000065,weight_decay=.0005,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg.STEPS,eta_min=3e-6)
    half = batch_size//2
    def get():
        return cfg.sample(bank,cfg.sample.mates,b.ROLES[side][0],None,half,side)[1:]
    def objective(*values):
        return cfg.loss(net,arm,ref,project,*values,side)
    # Graph capture allocates a private pool before timed replays begin.
    torch.cuda.reset_peak_memory_stats()
    step = CapturedStep(net,objective,get())
    for i in range(4+768//batch_size):
        if i==4:
            torch.cuda.synchronize()
            start = time.perf_counter()
        _,_,keep = step(get())
        opt.step()
        sched.step()
        int(keep.view(2,half)[:,half//4:].sum().item())
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    print(json.dumps(dict(batch=batch_size,device=torch.cuda.get_device_name(),inputs=768,
                          seconds=elapsed,ms_step=elapsed*1000*batch_size/768,
                          inputs_sec=768/elapsed,torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)),
          flush=True)


if __name__=="__main__":
    policy()
    for batch in (16,32,48,48,32,16):
        bench(batch)
        torch.cuda.empty_cache()
