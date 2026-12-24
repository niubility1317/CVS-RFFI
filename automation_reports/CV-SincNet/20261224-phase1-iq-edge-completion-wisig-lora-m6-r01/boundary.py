"""Frozen-model diagnosis on held source U only. No target inputs or identity labels."""
import json
import numpy as np
import torch
import bindings as b
import rx_run
import edge_completion_run as trial
from cross_equalizer import advance,rms,match


def tensor(a):
    return torch.frombuffer(bytearray(a.tobytes()),dtype=torch.complex64).reshape(a.shape)


@torch.no_grad()
def analyze():
    side = "wisig"
    torch.set_num_threads(2)
    rx_run.bind()
    ids = b.held_ids(side)
    clean = tensor(b.roles(side,"U_s")[0][ids])
    x = clean/rms(clean)
    models = {k:trial.restore(side,k) for k in trial.q.KEYS}
    rows = []
    for view in b.VIEWS[1:]:
        bank = np.load(b.source_parent(side)/"R0"/(view+".npy"),allow_pickle=False)
        y,s = tensor(bank[:,0]),tensor(bank[:,1])
        anchor = advance(s)
        def score(name,w):
            a = w if name=='clean_periodic_fill' else match(w/rms(w),x,anchor)
            error = (a-x).abs().square()
            rows.append(dict(view=view,model=name,n=len(w),visible=float(error[:,:-24].mean()),
                       tail=float(error[:,-24:].mean()),mean=float(error.mean()),
                       tail_fraction=float(error[:,-24:].sum()/error.sum())))
        shifted = torch.cat((x[:,:232],x[:,-64:-40]),1)
        score("clean_periodic_fill",shifted)
        score("measured_noiseless",anchor)
        for k,model in models.items():
            score(k,torch.cat([model(part) for part in y.split(32)]))
            report = b.read(trial.ROOT/side/k/"held.json")[view]
            if abs(rows[-1]["mean"]-report["new_error"])>.0001:
                raise ValueError("Different held population or forward pass")
    return rows


if __name__=="__main__":
    print(json.dumps(analyze()))
