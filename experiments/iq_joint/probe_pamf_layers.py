"""Offline source-only PAMF branch swaps with the fixed original readout. No fitting."""
from pathlib import Path
import sys
import csv
import numpy as np
import torch
from torch.nn import functional as F

from export_unified_g import native_model, policy
from export_long import held
from iq_inverse import power


class Readout:
    def __init__(self,side,root):
        self.side=side
        tags={"side":"","seed":""}
        self.f=torch.jit.load(str(root/(side+"-frozen.pt")),map_location="cpu",_extra_files=tags)
        if (tags["side"].decode(),int(tags["seed"]))!=(side,2026092701 if side=="wisig" else 2026092702):
            raise ValueError("Incorrect frozen teacher")
        self.f.eval()
        for param in self.f.parameters():
            param.requires_grad_(False)
        self.r=self.f.reader if side=="wisig" else self.f.reader.encoder
        self.b=self.r.core.id_backbone
        self.views=1 if side=="wisig" else 6
        # Append taps on a copy of the saved graph, leaving the deployed model alone.
        graph=self.b.graph.copy()
        keep=("t1","t2","t3","f1","f2","f3","pa_b1","pa_b2","pa_b3","pa_proj","pa_stats_proj","fuse")
        taps={}
        for n in graph.nodes():
            if n.kind()=="prim::CallMethod":
                name=list(n.inputs())[0].debugName().split(".")[0]
                if name in keep:
                    taps[name]=n.output()
                if name=="fuse":
                    taps["components"]=list(n.inputs())[1]
        if not set(keep).issubset(taps):
            raise RuntimeError("Missing tap")
        self.names=list(taps)
        result=graph.create("prim::TupleConstruct",list(graph.outputs())+list(taps.values()))
        result.output().setType(torch._C.TupleType([v.type() for v in result.inputs()]))
        graph.appendNode(result)
        graph.eraseOutput(0)
        graph.registerOutput(result.output())
        self.extract=torch._C._create_function_from_graph("with_taps",graph)

    def encode(self,u):
        flat=u.flatten(0,1) if self.views==6 else u
        (x,base,t2),*rest=self.extract(self.b._c,flat)
        d=dict(zip(self.names,rest,strict=True))
        d["time"],d["freq"],d["rho"]=d.pop("components").split((160,160,1),1)
        d["tf"]=self.b.cls_head.base_norm(d.pop("fuse"))
        d["pa"]=base-d["tf"]
        d["response"]=torch.tanh(self.r.response_gain)*self.r.response_projection(self.r.response(x))
        seq=self.r.sequence_pool
        for name,view in seq.views.named_children():
            d["view"+name]=view(t2)
        d["sequence"]=seq(t2)
        torch.testing.assert_close(d["sequence"],self.sequence(d),atol=2.e-6,rtol=2.e-5)
        d["per_view"]=base+d["response"]+d["sequence"]
        d["joint"]=d["per_view"].reshape(len(u),self.views,160).mean(1)
        return d

    def sequence(self,values):
        seq=self.r.sequence_pool
        packed=torch.cat([values["view"+str(i)] for i in range(3)],1)
        gain=torch.tanh(seq.gain_raw)*seq.code_with_constants[1].const_mapping["c0"]
        return gain*seq.output_norm(seq.output_projection(packed))

    def logits(self,h):
        return 30*F.linear(F.normalize(h,dim=1,eps=.0001),
                           F.normalize(self.b.cls_head.weight,dim=1,eps=.0001))

    def swap(self,left,right,keys):
        def get(k):
            return right[k] if k in keys else left[k]
        if "tf" in keys:
            tf=right["tf"]
        elif any(k in keys for k in ("time","freq","rho")):
            z=torch.cat([get(k) for k in ("time","freq","rho")],1)
            tf=self.b.cls_head.base_norm(self.b.fuse(z))
        else:
            tf=left["tf"]
        seq=get("sequence")
        if any(s.startswith("view") for s in keys):
            seq=self.sequence({q:get(q) for q in ("view0","view1","view2")})
        h=tf+get("pa")+get("response")+seq
        return self.logits(h.reshape(-1,self.views,160).mean(1))


def margin(q,idx):
    return q.gather(1,idx[:,None]).flatten()-q.masked_fill(F.one_hot(idx,q.size(1)).bool(),-torch.inf).amax(1)


def run(side,baseline,models,refs,readers,stats,out):
    y,trace=held(baseline,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Wrong side")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    net=native_model(side,"PR5",models).cuda()
    with torch.no_grad():
        z=torch.cat([net(q.cuda()).cpu() for q in y.split(12)])
        torch.testing.assert_close(z[:1],net(y[:1].cuda()).cpu(),atol=2.e-5,rtol=1.e-4)
    print("restored",side,len(z),flush=True)
    reader=Readout(side,readers)
    before={k:v.detach().clone() for k,v in reader.f.state_dict().items()}
    def prepare(w):
        if side=="wisig":
            return torch.view_as_real(w).transpose(1,2).contiguous()
        sys.path.insert(0,str(stats/"Joint"))
        from identify import lora_features
        with np.load(stats/"lora-stats.npz",allow_pickle=False) as d:
            return torch.from_numpy(lora_features(w.numpy(),d["median"],d["scale"]))
    truth,raw,restored=map(prepare,(x,y,z))
    events={}
    delta=[]
    branches=["time","freq","rho","tf","pa","response","sequence","time+sequence","tf+pa",
              "pa+response","tf+sequence","tf+pa+response","tf+pa+response+sequence",
              "view0","view1","view2","view0+view1","view0+view2","view1+view2",
              "sequence+pa","sequence+response","time+sequence+pa","tf+pa+sequence"]
    def add(kind,key,data):
        events.setdefault((kind,key),[]).append(torch.stack(data,1).detach())
    with torch.jit.optimized_execution(False):
        for a,b,c in zip(truth.split(10),raw.split(10),restored.split(10),strict=True):
            with torch.no_grad():
                ca,cz=reader.encode(a),reader.encode(c)
                label=reader.f(a).argmax(1)
                clean=reader.logits(ca["joint"])
                base=reader.logits(cz["joint"])
                for u,l in ((a,clean),(c,base)):
                    original=reader.f(u)
                    torch.testing.assert_close(original,l,atol=4.e-5,rtol=1.e-4)
                    if not torch.equal(original.argmax(1),l.argmax(1)):
                        raise ValueError("Readout mismatch")
                    delta.append(float((original-l).abs().max()))
                correct=base.argmax(1)==label
                raw_ok=reader.f(b).argmax(1)==label
                for name in branches:
                    keys=name.split("+")
                    patched=reader.swap(cz,ca,keys)
                    inv=reader.swap(ca,cz,keys)
                    h=patched.argmax(1)==label
                    add("swap",name,[correct.float(),raw_ok.float(),h.float(),(h&~correct).float(),
                                     (~h&correct).float(),(inv.argmax(1)!=label).float(),
                                     margin(patched,label)-margin(base,label)])
                if reader.views==6:
                    for n,ix in (("first",(0,1)),("average",(2,3)),("difference",(4,5))):
                        def patch_views(u,v):
                            data=u["per_view"].reshape(10,6,160).clone()
                            data[:,ix]=v["per_view"].reshape(10,6,160)[:,ix]
                            return reader.logits(data.mean(1))
                        m=patch_views(cz,ca)
                        h=m.argmax(1)==label
                        add("swap","segments_"+n,[correct.float(),raw_ok.float(),h.float(),(h&~correct).float(),
                            (~h&correct).float(),(patch_views(ca,cz).argmax(1)!=label).float(),margin(m,label)-margin(base,label)])
            # Local alignment sensitivity at PAMF input, not an update of the restorer.
            u=c.detach().requires_grad_(True)
            out_features=reader.encode(u)
            scores=reader.logits(out_features["joint"])
            g=torch.autograd.grad(margin(scores,label).sum(),u,retain_graph=True)[0].flatten(1)
            for key in ("t1","t2","t3","f1","f2","f3","pa_b1","pa_b2","pa_b3","time","freq","pa",
                        "response","sequence","tf","view0","view1","view2","per_view","joint"):
                actual=out_features[key].reshape(len(u),-1)
                wanted=ca[key].reshape(len(u),-1)
                dist=1-F.cosine_similarity(actual,wanted,dim=1)
                der=-torch.autograd.grad(dist.sum(),u,retain_graph=True)[0].flatten(1)
                align=F.cosine_similarity(der,g,dim=1)
                valid=(der.norm(dim=1)>1.e-8)&(g.norm(dim=1)>1.e-8)
                add("gradient",key,[correct.float(),raw_ok.float(),align,dist,valid.float()])
    for k,v in reader.f.state_dict().items():
        if not torch.equal(v,before[k]):
            raise ValueError("Teacher changed")
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","kind","layer","subset","n","anchor_agree","raw_agree","patched_agree","fixed","harmed",
                    "reverse_lost","mean_margin_change","valid_grad","mean_cos","negative_cos","feature_distance"])
        for (kind,key),rows in events.items():
            v=torch.cat(rows)
            if not v.isfinite().all() or len(v)!=300:
                raise ValueError("Invalid observation")
            for subset,mask in (("six",v[:,0]>=0),("low_suburban",torch.arange(len(v))//50==2),
                                ("low_urban",torch.arange(len(v))//50==5),("mismatch",v[:,0]==0),
                                ("lost",(v[:,0]==0)&(v[:,1]==1)),("retained",v[:,0]==1)):
                q=v[mask]
                if not len(q):
                    continue
                row=[side,kind,key,subset,len(q),int(q[:,0].sum()),int(q[:,1].sum())]
                if kind=="swap":
                    row.extend([*q[:,2:6].sum(0).int().tolist(),float(q[:,6].mean()),"","","",""])
                else:
                    d=q[q[:,4]>0,2]
                    row.extend(["","","","","",len(d),float(d.mean()) if len(d) else "",
                                int((d<0).sum()),float(q[:,3].mean())])
                w.writerow(row)
    print("VERIFIED",side,len(before),max(delta),len(events),flush=True)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
