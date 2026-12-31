"""Read-only source diagnostics. No changes to the frozen teacher or the PAMF model."""
from itertools import combinations
import time

import numpy as np
import torch
from torch.nn import functional as F

from common import BASE, DATA, N, K, VIEWS, check, read, save
from rec_model import distance


def episodes(h, tx, rx, *, open_stats=False, fold_embeddings=None):
    # For each RX, enroll on five distinct V records per retained TX on the other RXs.
    # Rotate the two withheld identities. No fitted class memory survives the call.
    h = F.normalize(h.float(),dim=1)
    labels = torch.tensor(tx.tolist(),device=h.device)
    classes = sorted(set(tx.tolist()))
    positive, negative, unknown = [], [], []
    known, correct = [], []
    if fold_embeddings is not None:
        check(fold_embeddings.shape==(len(np.unique(rx)),*h.shape),"wrong source-fold panel")
        fold_embeddings=F.normalize(fold_embeddings.float(),dim=-1)
    for k,r in enumerate(np.unique(rx)):
        # The same policy must produce every support and query embedding for this held RX.
        panel=h if fold_embeddings is None else fold_embeddings[k]
        ids = [np.flatnonzero((tx==c)&(rx!=r))[:5].tolist() for c in classes]
        p = F.normalize(panel[torch.tensor(ids,device=h.device)].mean(1),dim=1)
        take = np.flatnonzero(rx==r).tolist()
        d = 1-panel[take]@p.T
        y = labels[take]
        for a,b in combinations(classes,2):
            mask = (y==a)|(y==b)
            d0 = d.clone()
            d0[:,[a,b]] = 4
            unknown.append(d0[mask].amin(1))
            if open_stats:
                score, predicted = d0[~mask].min(1)
                known.append(score)
                correct.append(predicted==y[~mask])
            positive.append(d[~mask].gather(1,y[~mask,None]).flatten())
            d0.scatter_(1,y[:,None],4.)
            negative.append(d0[~mask].amin(1))
    p,n,u = [torch.cat(x) for x in (positive,negative,unknown)]
    a,b,c = (float(z.quantile(q)) for z,q in ((p,.9),(n,.1),(u,.1)))
    result = dict(same90=a,wrong10=b,unknown10=c,id_margin=b-a,open_margin=c-a,
                  feature_var=float(h.var(0).sum()))
    if open_stats:
        from anchor import proxy_stats
        result.update(proxy_stats(torch.cat(known),torch.cat(correct),u))
    return result


def fit_probes(net,side,batches,checked):
    # Frozen post-hoc ridge probes use L_s identities and L_s/U_s RX only.
    features, labels, radios, swaps = [],[],[],[]
    for j,(y,t) in enumerate(batches(side,"REL",0)):
        if j == 96:
            break
        data = checked(side,y,t)
        inv = data[2].cuda()[::3]
        z = net.encode(data[0].cuda()[inv])
        features.append(z[4])
        labels.append(data[3].cuda())
        radios.append(data[4].cuda())
        if j >= 24:
            continue
        scene = t["scene"][:,0,0]
        # Each wrong donor comes from a distinct group with the same named scene.
        other = [np.flatnonzero((scene==s)&(np.arange(10)!=i)) for i,s in enumerate(scene)]
        valid = [i for i,v in enumerate(other) if len(v)]
        if not valid:
            continue
        sel = torch.tensor(valid,device="cuda")*4
        wrong = torch.tensor([int(other[i][0]) for i in valid],device="cuda")*4
        ctx = tuple(v[sel] for v in z)
        truth = data[1].cuda()[sel]
        for ph in (z[4][sel],z[4][sel+1],z[4][wrong],torch.zeros_like(ctx[4])):
            swaps.append(distance(net.decode(ctx,ph)[0],truth).mean())
    a = torch.cat(features)
    def solve(y,k):
        ok = y>=0
        x = a[ok]
        return torch.linalg.solve(x.T@x+torch.eye(x.shape[1],device=x.device),
                                  x.T@F.one_hot(y[ok],k).float())
    return (solve(torch.cat(labels),K[side]),solve(torch.cat(radios),5),
            torch.stack(swaps).reshape(-1,4).mean(0).tolist())


@torch.no_grad()
def validate(net,side,arm,folder,exact,batches,checked,tensor):
    started = time.perf_counter()
    model = net.teacher
    a,b,swap = fit_probes(model,side,batches,checked)
    src = DATA/"validation"/side
    cfg = read(src/"complete.json")
    check(cfg["role"]=="V" and cfg["side"]==side and cfg["additional_shift"]==0
          and cfg["crop"]==[24,24+N[side]] and cfg["n"]==(1080 if side=="wisig" else 600),"V provenance")
    with np.load(src/"panel.npz",allow_pickle=False) as data:
        tx,rx = data["tx"],data["rx"]
        tx_t = torch.tensor(tx.tolist(),device="cuda")
        rx_t = torch.tensor(np.searchsorted(np.unique(rx),rx).tolist(),device="cuda")
        rows = {}
        for view,raw in zip(VIEWS,[data["clean"],*data["y"].transpose(1,0,2)]):
            pred,features,code,stage_error = [],[],[],[]
            clean = data["clean"]
            for i in range(0,len(raw),48):
                y = tensor(raw[i:i+48]).cuda()
                x = tensor(clean[i:i+48]).cuda()
                ctx = model.encode(y)
                z,stages,g = model.decode(ctx)
                code.append(ctx[4])
                order = (y,*stages,z)
                stage_error.append(torch.stack([distance(v,x) for v in order],1))
                logits,h = exact(torch.cat(order))
                check(torch.isfinite(logits).all() and torch.isfinite(h).all(), "invalid V output")
                pred.append(logits.argmax(1).reshape(len(order),len(y)).T)
                features.append(h[-len(y):])
            code = torch.cat(code)
            hit = torch.cat(pred)==tx_t[:,None]
            rows[view] = dict(n=len(tx),step_accuracy=hit.float().mean(0).tolist(),
                              phase_aligned_error=torch.cat(stage_error).mean(0).tolist(),
                              fix=int((~hit[:,0]&hit[:,-1]).sum()),harm=int((hit[:,0]&~hit[:,-1]).sum()),
                              tx_probe=float(((code@a).argmax(1)==tx_t).float().mean()),
                              rx_probe=float(((code@b).argmax(1)==rx_t).float().mean()),
                              condition_var=float(code.var(0).sum()),**episodes(torch.cat(features),tx,rx))
            print("SOURCE_V",view,rows[view]["step_accuracy"][-1],flush=True)
    delta = [v["step_accuracy"][-1]-v["step_accuracy"][0] for v in rows.values()]
    from replay import tangent
    held = torch.cat([tensor(np.load(f,allow_pickle=False)) for f in sorted((BASE/"pairs/v0").glob("b*/held.npy"))])
    check(len(held)==256,"held hardware count")
    measured = torch.stack([torch.stack(tangent(model,v.cuda())) for v in held.split(16)]).mean(0)
    save(folder/"validation.json",dict(arm=arm,side=side,views=rows,swap_self_correct_wrong_zero=swap,
         held_memory_error_gain_cosine=measured.tolist(),
         clean_delta=delta[0],six_delta=sum(delta[1:])/6,seconds=time.perf_counter()-started,
         peak_mib=torch.cuda.max_memory_reserved()//2**20))
