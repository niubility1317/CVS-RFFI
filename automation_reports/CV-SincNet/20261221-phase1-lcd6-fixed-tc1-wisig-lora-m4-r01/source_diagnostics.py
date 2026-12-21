"""Read-only CPU analysis of the same frozen source U tensors. Run in the fixed TC1 release."""
import sys
import json
import torch
from pathlib import Path
import lcd6_shared_run as r
import lcd6_shared as m
import bindings as b
from fit import load

torch.set_num_threads(2)


@torch.no_grad()
def diagnostic(side, keys):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    nets = {}
    for k in keys:
        path = (r.FIXED_ROOT if k in m.FIXED else r.ROOT)/side/k
        r.validate(side,k,b.read(path/"frozen.json"))
        model = load(path/"final.pt",m.build(k,b.N[side]))
        module = model.base.parent.library.base.base
        nets[k] = (module.net, module.tc.prior.coef)
        del model,module
    assigned = r.bank.ids_for(side)
    hidden, rows = [], {}
    def add(k, group, actual, expected, z):
        # Mean over samples of normalized squared error and normalized teacher power.
        scale = z.abs().square().mean(1)
        e = (actual-expected).abs().square().mean(1)/scale
        p = expected.abs().square().mean(1)/scale
        dot = (actual*expected.conj()).real.mean(1)/scale
        q = actual.abs().square().mean(1)/scale
        pair = rows.setdefault((k,group),torch.zeros(5,dtype=torch.float64))
        pair += torch.stack((e,p,dot,q,torch.ones_like(q))).double().sum(1)
    for j in range(8):
        ids = r.bank.pieces(assigned[j])[r.bank.schedule(True,0,j)[0]]
        original = r.read_bank(side,j,ids)["data"]
        # 25 of every 150 packets per shard, both noise draws and every scene.
        offset = (torch.arange(25)*6+j%6)*6
        ix = (offset[:,None]+torch.arange(6)).flatten()
        for batch in torch.cat((ix,ix+900)).split(20):
            data = {k:original[k].index_select(0,batch) for k in
                    ("y","a","z","terms","weights","logits","state","hidden","changes")}
            y,a,z,t = (data[k] for k in ("y","a","z","terms"))
            hidden.append(data["hidden"].transpose(2,3).reshape(-1,12))
            p = m.orientation(y,z)[0]
            u,v = data["changes"].unbind(1)
            for k,(net,coef) in nets.items():
                h = net.encode(y,a,t[:,0],data["logits"],data["state"])
                if k not in m.FIXED:
                    out = net.complete(h,a,t[:,0],data["logits"])
                    weights = data["weights"]@coef
                    for idx,g in ((1,"WC3"),(2,"CM3")):
                        w = weights[:,idx:idx+1]
                        add(k,g,w*out[:,idx],w*t[:,idx],z)
                # Fixed teacher input even for the jointly trained variants.
                pred = net.edit(h,y,a,z)[0]
                left, right = (1-p)*pred[:,0], p*pred[:,1]
                add(k,"spectral_8",left,(1-p)*u,z)
                add(k,"time_4",right,p*v,z)
                add(k,"combined",left+right,(1-p)*u+p*v,z)
    output = []
    for (k,g),values in rows.items():
        e,p,d,q,n = values.tolist()
        assert n==2400 and p>0 and q>0
        output.append(dict(side=side,key=k,group=g,n=int(n),teacher_rms_pct=100*(p/n)**.5,
                      error_rms_pct=100*(e/n)**.5,relative_error_pct=100*(e/p)**.5,
                      student_over_teacher=(q/p)**.5,cosine=d/(p*q)**.5))
    x = torch.cat(hidden).double()
    spectral = {}
    for name,cols in (("spectral_8",x[:,:8]),("time_4",x[:,8:]),("all_12",x)):
        corr = torch.corrcoef(cols.T)
        eig = torch.linalg.eigvalsh(corr).flip(0)
        spectral[name] = (100*eig.cumsum(0)/eig.sum()).tolist()
    return dict(stats=output,shared_variance=spectral)


if __name__=="__main__":
    print(json.dumps(diagnostic(sys.argv[1],sys.argv[2:]),allow_nan=False))
