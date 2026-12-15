"""Train on matched closed-form simulator summaries; predict on single received IQ."""
from types import SimpleNamespace
import sys
import numpy as np
import torch
import bindings as b
from fit import policy
from many import Balanced, LONG_STEPS, RUN as BANK, SEED
import physical_traces as traces
from path_n5 import ARMS, RUN, PathN5, penalty
import efficient_run as clean
import refine_run as rr


def load_trace(side,n):
    directory = b.RUNS/traces.RUN/side
    meta = b.read(directory/"complete.json")
    keys = ("side","source","extension","seed","extra_seed","block","fields",
            "observations","target_reads","U_label_reads")
    same_call = b.PARENT==b.RUNS/b.RX_RUN
    aligned = (meta.get("binding")=="IQ, signal and trace from the same simulator call"
               if same_call else 0<=meta.get("max_abs_error",float("inf"))<=2e-6)
    if tuple(meta[k] for k in keys)!=(side,str(b.PARENT/side),str(b.RUNS/BANK/side),
            b.SEED,SEED,64,list(traces.FIELDS),n*12,0,0) or not aligned:
        raise ValueError("Unmatched source trace")
    data = np.load(directory/"trace.npy",mmap_mode="r",allow_pickle=False)
    if data.shape!=(n,6,2,b.N[side]//64,16) or data.dtype!=np.float32:
        raise ValueError("Wrong trace geometry")
    return data


class Aligned(Balanced):
    def plan(self,half):
        chosen,slots,mask = super().plan(half)
        self.slots,self.clean = slots.ravel(),mask.ravel()
        return chosen,slots,mask

    def __call__(self,bank,mates,nL,rng,half,side):
        ids,x,y,s,offset = super().__call__(bank,mates,nL,rng,half,side)
        tags = self.trace[ids,self.slots,np.arange(len(ids))%2]
        if self.clean.any():
            # A substituted clean packet has identity response and no extra receiver.
            tags[self.clean] = 0
            tags[self.clean,:,0] = 1
            rows = bank[ids[self.clean],0]
            tags[self.clean,:,11] = (abs(rows.reshape(len(rows),-1,64))**2).mean(-1)
        raw = torch.frombuffer(bytearray(tags.tobytes()),dtype=torch.float32)
        return ids,x,y,s,offset,raw.view(*tags.shape).cuda()


def recipe(side,arm,training):
    if side not in b.SIDES or arm not in ARMS:
        raise ValueError("Unexpected N5 variant")
    cfg = SimpleNamespace(RUN=RUN,ARMS=(arm,),SEED=SEED,STEPS=LONG_STEPS[side],
                         model=PathN5,exposures=1,graph=True,backup_every=4000)
    if training:
        src = b.source_parent(side)
        mates = np.load(src/"mate.npy",allow_pickle=False)
        cfg.sample = Aligned(mates,b.ROLES[side][0],side,True)
        cfg.sample.trace = load_trace(side,len(mates))
        cache = clean.read_cache(side,b.RUNS/clean.RUN/side)
        cfg.with_ids = True
        def objective(net,key,ref,project,x,y,s,offset,trace,ids,domain):
            targets = tuple(v.index_select(0,ids) for v in cache)
            return clean.loss(net,key,ref,project,x,y,s,offset,domain,targets,
                auxiliary=lambda state,estimate:penalty(key,state,estimate,y,s,trace))
        cfg.loss = objective
    return cfg


def smoke(side):
    cfg = recipe(side,"Z7",True)
    ref,exact,project = b.get_reader(side)
    bank = rr.training_bank(side,b.source_parent(side))
    ids,x,y,s,offset,t = cfg.sample(bank,cfg.sample.mates,cfg.sample.nL,None,
                                   8 if side=="lora" else 48,side)
    def energy(z):
        return z.abs().square().reshape(len(x),-1,64).mean(-1)
    torch.testing.assert_close(t[...,11],energy(s),rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(t[...,12],energy(y-s),rtol=2e-5,atol=2e-6)
    net = rr.init(side,"Z7",cfg,bank)
    indices = torch.tensor(ids.tolist(),device=y.device)
    value,_ = cfg.loss(net,"Z7",ref,project,x,y,s,offset,t,indices,side)
    value.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        if not value.isfinite() or rr.decide(ref,exact(net(y)),side).shape!=(len(y),):
            raise ValueError("Invalid source-only pass")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(value.detach()),flush=True)


if __name__=="__main__":
    action,side = sys.argv[1:3]
    if action=="smoke":
        policy()
        smoke(side)
    else:
        rr.main(recipe(side,sys.argv[3],action=="train"))
