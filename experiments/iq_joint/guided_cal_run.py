"""Train only a correction network. The parent and PAMF always stay frozen."""
import sys
import time
import torch
import bindings as b
from bench_profile import get_model
from capture_step import CapturedStep
from fit import policy,load,export
from guided_cal import RUN,ARMS,SEED,STEPS,BATCH,Head,Guided,batches,objective
from many import RUN as ORIGINAL
from measure_run import predict_native
from refine_run import training_bank


def training(side,arm,out,smoke=False):
    src = b.source_parent(side)
    bank = training_bank(side,src)
    parent = get_model(b.RUNS,side,"N5")
    reader,_,project = b.get_reader(side)
    torch.manual_seed(SEED)
    head = Head(arm).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0005,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-5)
    fn = lambda x,y,s:objective(arm,parent,head,reader,project,side,x,y,s)
    accepted = seen = 0
    start = time.monotonic()
    for step,(x,y,s,u) in enumerate(batches(side,bank),1):
        if step==1:
            captured = CapturedStep(head,fn,(x,y,s))
        loss,norm,keep = captured((x,y,s))
        if smoke:
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(loss),float(norm),flush=True)
            return
        opt.step()
        sched.step()
        accepted += int((keep&u).sum())
        seen += int(u.sum())
        if step in (1,10,STEPS) or step%512==0:
            print("FIT",side,arm,step,STEPS,float(loss),float(norm),time.monotonic()-start,flush=True)
    epochs = STEPS*BATCH[side]//(2048*14)
    if step!=STEPS or seen!=epochs*1536*14:
        raise RuntimeError("Unexpected sample exposure")
    export(out/"head.pt",head)
    trainable = sum(w.numel() for w in head.parameters())
    b.save(out/"frozen.json",dict(side=side,stage=arm,seed=SEED,steps=STEPS,epochs=epochs,
         seconds=time.monotonic()-start,params=sum(w.numel() for w in parent.parameters())+trainable,
         trainable=trainable,teacher=True,reader_seed=2026092701 if side=="wisig" else 2026092702,
         source=str(src),extra=str(b.RUNS/ORIGINAL/side),parent=str(b.RUNS/ORIGINAL/side/"N5"),
         L=512,U=1536,corrupt_views=12,U_label_reads=0,target_reads=0,pseudo_accepted=accepted,
         pseudo_exposure=seen,peak_MiB=torch.cuda.max_memory_allocated()//2**20))
    print("FROZEN",side,arm,flush=True)


def main(stage,side,arm=None):
    if side not in b.SIDES or (stage!="smoke" and arm not in ARMS):
        raise ValueError("Invalid guidance row")
    root = b.RUNS/RUN/side
    if stage=="smoke":
        training(side,ARMS[-1],None,True)
        return
    out = root/arm
    if stage=="train":
        training(side,arm,out)
    elif stage=="predict":
        m = b.read(out/"frozen.json")
        keys = ("side","stage","parent","source","extra","reader_seed","steps","seed","target_reads","U_label_reads")
        if tuple(m[k] for k in keys)!=(side,arm,str(b.RUNS/ORIGINAL/side/"N5"),str(b.PARENT/side),
                str(b.RUNS/ORIGINAL/side),2026092701 if side=="wisig" else 2026092702,STEPS,SEED,0,0):
            raise ValueError("Wrong frozen head")
        head = load(out/"head.pt",Head(arm)).cuda().eval().requires_grad_(False)
        predict_native(side,arm,out,Guided(get_model(b.RUNS,side,"N5"),head).eval())
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,arm)
    else:
        raise ValueError(stage)


if __name__=="__main__":
    policy()
    main(*sys.argv[1:])
