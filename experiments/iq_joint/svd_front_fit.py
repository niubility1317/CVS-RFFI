"""Train only on paired original R148 noise-free and noisy source IQ."""
import torch
import frame_guard_run as source
import channel_teacher as teacher
import svd_front as q


def fit(side,models,smoke):
    ids,groups = source.assignment(side)
    model = next(iter(models.values())).calibrator
    if any(m.calibrator is not model for m in models.values()):
        raise ValueError("Estimate once per dataset")
    held = 8 if side=="wisig" else 4
    rows = []
    for j in range(1 if smoke else 16):
        item = source.bank.source(side,j,ids)
        train,_ = source.split(item,groups,held)
        ix = teacher.indices(train)
        signal = teacher.channel(side,j,ids,item,ix)
        y = item["data"]["y"]
        chunk = 48 if side=="lora" else 256
        def collect(x,s):
            if len(x)!=len(s):
                raise ValueError("Wrong channel reference")
            for a,b in zip(x.split(chunk),s.split(chunk),strict=True):
                rows.append(q.design(a.cuda(),b.cuda()))
                if smoke:
                    return
        collect(y[ix],signal)
        collect(y[ix+1800],signal)
        collect(y[3600+train],y[3600+train])
        print("DESIGN",side,j+1,flush=True)
    columns = tuple(torch.cat(col) for col in zip(*rows,strict=True))
    n = len(columns[0])
    if (not smoke and n!=49920*(2 if side=="wisig" else 1)) or not all(t.isfinite().all() for t in columns):
        raise ValueError("Wrong count or nonfinite calibration")
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,q.STEPS,eta_min=.00003)
    rng = torch.Generator(device="cuda").manual_seed(q.SEED+1)
    history = []
    with torch.enable_grad():
        for step in range(1 if smoke else q.STEPS):
            pick = torch.randint(n,(192,),generator=rng,device="cuda")
            optimizer.zero_grad(set_to_none=True)
            error,log = q.objective(model,*[c[pick] for c in columns])
            error.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if smoke and not norm>0:
                raise ValueError("Inactive loss")
            optimizer.step()
            scheduler.step()
            if step%200==199:
                history.append(dict(step=step+1,loss=log.tolist()))
                print("FIT",side,history[-1],flush=True)
    model.eval().requires_grad_(False)
    return dict(design_rows=n,updates=step+1,history=history)
