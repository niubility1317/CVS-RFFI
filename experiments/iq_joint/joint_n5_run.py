"""Factorial source-only continuation of N5 with its own complete PAMF reader."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
from many import Many, Balanced, LONG_STEPS, RUN as N5_RUN, SEED as N5_SEED
from fit import policy, export, load, fine_reader, guide
from measurement import physical_loss
from panel import JOINT_ARMS as ARMS
from measure_run import predict_native
from refine_run import training_bank, parent
from efficient_run import RUN as CLEAN_RUN, read_cache, reader_seed

RUN = "20261215-phase1-iq-n5-joint-pamf-wisig-lora-m12-r32"
SEED = 2026121574
STEPS = {"wisig":1568,"lora":4150}
UPDATE_G = ("JT1","JT3","JT4","JT5")
UPDATE_F = ("JT0","JT2","JT3","JT4","JT5")


def origin(side):
    src,s3 = parent(side)
    key = "Z0" if b.PARENT==b.RUNS/b.RX_RUN else "N5"
    p = b.RUNS/N5_RUN/side/key
    f = b.read(p/"frozen.json")
    keys = ("side","stage","seed","steps","base_steps","source","parent","reader_seed",
            "teacher","U_label_reads","target_reads")
    if tuple(f[k] for k in keys)!=(side,key,N5_SEED,LONG_STEPS[side],6000,str(src),str(s3),
                                   reader_seed(side),True,0,0):
        raise ValueError("Incompatible N5 lineage")
    return src,p


def labelled(ids,labels,nL,device):
    if labels.shape!=(nL,):
        raise ValueError("Allow L labels only")
    L = np.flatnonzero(ids<nL)
    U = np.flatnonzero(ids>=nL)
    if len(L)*4!=len(ids) or (ids<0).any():
        raise ValueError("Invalid L/U ratio")
    return L.tolist(),U.tolist(),torch.tensor(labels[ids[L]].tolist(),device=device,dtype=torch.long)


def objective(arm,side,g,ref,student,project,batch,cache,labels,nL):
    ids,x,y,s,offset = batch
    L,U,truth = labelled(ids,labels,nL,y.device)
    index = torch.tensor(ids.tolist(),device=y.device)
    ground,teacher,h0 = (v.index_select(0,index) for v in cache)
    prob,pl = teacher.softmax(1).max(1)
    keep = prob>=.95
    total = 0.
    if arm=="JT0":
        features = project(y)
    else:
        z,denoised,timing = g(y,aux=True)
        features = project(z)
        if arm in UPDATE_G:
            pred,h = b.forward(ref,features,side)
            total = physical_loss(z,denoised,timing,y,x,s,offset)
            total = total+.26*guide(pred,h,teacher,h0)+.08*(
                F.cross_entropy(pred,pl,reduction="none")*keep).mean()+.10*F.smooth_l1_loss(features,ground)
    # JT5 updates both models on the same inputs, but removes only the student-to-G gradient.
    packet = features.detach() if arm=="JT5" else features
    scores,emb = b.forward(student,torch.cat((ground,packet)),side)
    c,p = scores.chunk(2)
    ce = F.cross_entropy(c[L],truth,label_smoothing=.01)
    ce = ce+.68*F.cross_entropy(p[L],truth,label_smoothing=.01)
    ssl = (F.cross_entropy(p[U],pl[U],reduction="none")*keep[U]).mean()
    anchor = 0. if arm=="JT4" else 1.5*guide(c,emb[:len(y)],teacher,h0)
    return total+.10*(ce+ssl+anchor),keep[U]


def train(side,arm,folder,*,smoke=False):
    torch.manual_seed(SEED)
    src,p = origin(side)
    nL = b.ROLES[side][0]
    labels = b.roles(side,"L_s",labels=True)[2]
    bank = training_bank(side,src)
    if side=="wisig":
        iq = b.roles(side,"L_s")[0]
        norm = iq/np.sqrt(np.mean(abs(iq)**2,axis=1,keepdims=True))
        if not np.allclose(norm,bank[:nL,0],rtol=1e-5,atol=2e-6):
            raise ValueError("Labelled source IQ is not in training bank order")
    mates = np.load(src/"mate.npy",allow_pickle=False)
    sample = Balanced(mates,nL,side,True,seed=SEED)
    cache = read_cache(side,b.RUNS/CLEAN_RUN/side)
    ref,exact,project = b.get_reader(side)
    g = load(p/"final.pt",Many("N5")).cuda().eval().requires_grad_(arm in UPDATE_G)
    student = fine_reader(ref,side) if arm in UPDATE_F else ref
    modules = []
    if arm in UPDATE_G:
        modules.append((g,.000012))
    if arm in UPDATE_F:
        modules.append((student,.000002))
    groups = [dict(params=[p for p in mod.parameters() if p.requires_grad],lr=rate)
              for mod,rate in modules]
    opt = torch.optim.AdamW(groups,weight_decay=.0005,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS[side],eta_min=1e-7)
    start = time.monotonic()
    accepted = exposure = 0
    for step in range(1,(1 if smoke else STEPS[side])+1):
        batch = sample(bank,mates,nL,None,8 if side=="lora" else 48,side)
        opt.zero_grad(set_to_none=True)
        value,keep = objective(arm,side,g,ref,student,project,batch,cache,labels,nL)
        value.backward()
        for group in groups:
            norm = torch.nn.utils.clip_grad_norm_(group["params"],1.,error_if_nonfinite=True)
            if smoke and norm<=0:
                raise ValueError("Missing joint gradient")
        if not value.isfinite():
            raise FloatingPointError("Nonfinite loss")
        opt.step()
        sched.step()
        accepted += int(keep.sum().item())
        exposure += len(keep)
        if step in (1,10) or step%400==0:
            print("FIT",side,arm,step,STEPS[side],float(value.detach()),
                  round(time.monotonic()-start,1),accepted,exposure,flush=True)
    if smoke:
        with torch.no_grad():
            out,_ = b.forward(student,exact(g(batch[2])),side)
            if out.shape!=(len(batch[2]),b.CLASSES[side]) or not out.isfinite().all():
                raise ValueError("Bad joint prediction")
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    export(folder/"final.pt",g)
    export(folder/"reader.pt",student)
    b.save(folder/"coverage.json",sample.coverage())
    b.save(folder/"frozen.json",dict(side=side,stage=arm,steps=STEPS[side],seed=SEED,
          base_steps=6000+LONG_STEPS[side],source=str(src),parent=str(p),teacher=True,
          reader_seed=reader_seed(side),pseudo_accepted=accepted,pseudo_exposure=exposure,
          U_label_reads=0,target_reads=0,labelled_identity_updates=True,
          g_updated=arm in UPDATE_G,f_updated=arm in UPDATE_F,
          params=sum(t.numel() for t in g.parameters()),trainable=sum(t.numel() for x in groups for t in x["params"]),
          peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=time.monotonic()-start))


def run(stage,side,arm=None,*,run_id=RUN):
    if side not in b.SIDES or (stage!="smoke" and arm not in ARMS):
        raise ValueError("Unexpected joint experiment")
    if stage=="smoke":
        train(side,"JT3",None,smoke=True)
        return
    folder = b.RUNS/run_id/side/arm
    if stage=="train":
        train(side,arm,folder)
    elif stage=="predict":
        src,p = origin(side)
        meta = b.read(folder/"frozen.json")
        keys = ("side","stage","seed","steps","source","parent","target_reads","U_label_reads","reader_seed")
        if tuple(meta[k] for k in keys)!=(side,arm,SEED,STEPS[side],str(src),str(p),0,0,reader_seed(side)):
            raise ValueError("Wrong frozen checkpoint")
        g = load(folder/"final.pt",Many("N5")).cuda().eval().requires_grad_(False)
        predict_native(side,arm,folder,g,reader_path=folder/"reader.pt")
    elif stage=="score" and side=="wisig":
        from score import score
        score(folder,side,arm)
    else:
        raise ValueError("Independent LoRa scoring only")


if __name__=="__main__":
    policy()
    run(*sys.argv[1:])
