"""Cache the immutable PM0 chart, then export and exercise each standalone ZIP."""
import csv
from pathlib import Path
import runpy
import sys
import tempfile
import time
import zipfile
import numpy as np
import torch
from torch import nn

import bindings as b
from action_surface import chart,move,waveform
from export_long import held
from export_unified_g import native_model,policy


class BenefitSolve(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.head=head

    def forward(self,candidates,ctx,local):
        from candidate_benefit import choose
        return choose(candidates,self.head.choice(ctx,local))


def load_pool(side,root):
    from candidate_benefit import Proposals,EDITORS
    pool=Proposals(b.N[side])
    for i,key in enumerate(EDITORS):
        net=native_model(side,key,root)
        if not i:
            pool.base=net.parent
        pool.edits[i]=net.editor
    return pool.eval()


class TwinChart(nn.Module):
    def __init__(self,parent):
        super().__init__()
        self.parent=parent

    def forward(self,y):
        from twin_residual import observe
        return observe(self.parent,y)


class PathSolve(nn.Module):
    def __init__(self,editor):
        super().__init__()
        self.editor=editor

    def forward(self,waves,steps):
        return self.editor(waves[:,0],waves[:,3])[0]


class FingerprintSolve(nn.Module):
    def __init__(self,editor):
        super().__init__()
        self.editor=editor

    def forward(self,waves,steps):
        return self.editor(waves[:,0],waves[:,3])


class TwinSolve(nn.Module):
    def __init__(self,editor):
        super().__init__()
        self.editor=editor

    def forward(self,waves,steps):
        return self.editor(waves,steps)[0]


class Chart(nn.Module):
    def __init__(self,prior):
        super().__init__()
        self.prior=prior

    def forward(self,y):
        _,_,frame,features=chart(self.prior,y)
        return (*frame,features)


class Solve(nn.Module):
    def __init__(self,value):
        super().__init__()
        self.value=value

    def forward(self,u,v,na,nb,features):
        frame=u,v,na,nb
        if hasattr(self.value,"augment"):
            features=self.value.augment(frame,features)
        return waveform(move(frame,self.value.decide(self.value(features))))


def trace(module,example,path,side,key,device):
    model=torch.jit.freeze(torch.jit.trace(module.eval(),example,check_trace=False))
    if path.exists():
        raise FileExistsError(path)
    model.save(str(path),_extra_files=dict(side=side,length=str(b.N[side]),stage=key,backend=device))


def sample(source,side):
    y,_=held(source,side)
    return y.view(6,50,-1)[:,:3].reshape(-1,b.N[side])


def prepare(source,pm,dest,*,twin=False,pool=False):
    dest.mkdir(parents=True,exist_ok=False)
    for side in b.SIDES:
        if pool:
            anchor="TR_ALL"
            net=load_pool(side,pm)
        else:
            anchor="TC1" if twin else "PM0"
            net=(TwinChart if twin else Chart)(native_model(side,anchor,pm)).eval()
        z=sample(source,side)[:1]
        for device in ("cpu","cuda"):
            trace(net.to(device),(z.to(device),),dest/f"chart-{side}-{device}.pt",side,anchor,device)
            print("CHART",side,device,flush=True)
    print("CHART_READY",flush=True)


def export(source,weights,dest,key):
    chart_dir=dest/"shared"
    directory=dest/key
    directory.mkdir()
    for side in b.SIDES:
        net=native_model(side,key,weights)
        x=sample(source,side)[:1]
        for dev in ("cpu","cuda"):
            net=net.to(dev)
            with torch.no_grad():
                if key.startswith("HX"):
                    args=TwinChart(net.parent)(x.to(dev))
                    solver=PathSolve(net.editor)
                elif key.startswith("FP"):
                    args=TwinChart(net.parent)(x.to(dev))
                    solver=FingerprintSolve(net.editor)
                elif key.startswith(("BQ","PR")):
                    args=net.pool(x.to(dev))
                    solver=BenefitSolve(net.head)
                elif key.startswith("TR"):
                    args=TwinChart(net.parent)(x.to(dev))
                    solver=TwinSolve(net.editor)
                else:
                    args=Chart(net.prior)(x.to(dev))
                    solver=Solve(net.value)
            trace(solver,args,directory/f"solver-{side}-{dev}.pt",side,key,dev)
    file=dest/"single-models"/(key+".zip")
    file.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(file,"x",compression=zipfile.ZIP_STORED) as z:
        z.write(Path(__file__).with_name("restore_shared.py"),"restore.py")
        z.write(dest/"README.md","README.md")
        z.writestr("VERSION",key)
        for side in b.SIDES:
            for dev in ("cpu","cuda"):
                for source_dir,role in ((chart_dir,"chart"),(directory,"solver")):
                    q=source_dir/f"{role}-{side}-{dev}.pt"
                    z.write(q,"models/"+q.name)
    with tempfile.TemporaryDirectory(dir=dest) as td, (dest/(key+".csv")).open("x",encoding="utf8",newline="") as f:
        with zipfile.ZipFile(file) as z:
            if len(z.namelist())!=11:
                raise ValueError("Incomplete standalone export")
            z.extractall(td)
        impl=runpy.run_path(str(Path(td)/"restore.py"))
        w=csv.writer(f)
        w.writerow(["model","side","device","n","max_abs","relative_rms","p50_ms","p90_ms","zip_bytes"])
        for side in b.SIDES:
            net=native_model(side,key,weights)
            xs=sample(source,side)
            for dev in ("cpu","cuda"):
                api=impl["Restorer"](dev)
                net=net.to(dev).eval()
                errors=[]
                with torch.inference_mode():
                    for x in xs:
                        ref=net(x[None].to(dev))[0].cpu()
                        actual=torch.from_numpy(api(x.numpy()))
                        torch.testing.assert_close(actual,ref,atol=2.e-5,rtol=1.e-4)
                        errors.append([float((actual-ref).abs().max()),
                                       float((actual-ref).norm()/ref.norm().clamp_min(1.e-9))])
                    for _ in range(6):
                        api(xs[0].numpy())
                    delays=[]
                    for x in xs:
                        t=time.perf_counter()
                        api(x.numpy())
                        delays.append(1.e3*(time.perf_counter()-t))
                row=[key,side,dev,len(errors),*np.max(errors,axis=0),*np.percentile(delays,[50,90]),file.stat().st_size]
                w.writerow(row)
                f.flush()
                print("ZIP_CHECK",*row,flush=True)
    print("PACK_OK",key,flush=True)


if __name__=="__main__":
    policy()
    if sys.argv[1]=="pool_chart":
        prepare(*map(Path,sys.argv[2:]),pool=True)
    elif sys.argv[1] in ("chart","twin_chart"):
        prepare(*map(Path,sys.argv[2:]),twin=sys.argv[1]=="twin_chart")
    elif sys.argv[1]=="export":
        export(*map(Path,sys.argv[2:5]),sys.argv[5])
    else:
        raise ValueError("Invalid export operation")
