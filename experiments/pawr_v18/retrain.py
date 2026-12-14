import sys
from pathlib import Path
from importlib import import_module
import numpy as np
import torch

def setup(project):
    release=project/"releases"/"20261214-phase1-pawr-symmetry-lora-wisig-s2026122433-r01-release"
    roots=project/"releases"
    names=(
        "20261211-phase1-pawr-consistency-focused-lora-wisig-s2026121309-r01-release",
        "20261211-phase1-pawr-local-selector-lora-wisig-s2026121289-r01-release",
        "20261211-phase1-pawr-benefit-risk-lora-wisig-s2026121261-r02-release",
        "20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r02-release",
        "20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r02-release",
        "20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r02-release",
        "20261210-phase1-same-domain-dual-branch-lora-wisig-s2026121151-r02-release",
    )
    methods=[release,*(roots/n for n in names)]
    replay=roots/"20261207-diagnostic-r168-branch-prefix-lora-wisig-s2026120744-r01-release"
    teacher=roots/"20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98-release"
    reader=roots/"20261125-phase1-wisig-native-fir-source-m4-r01-release"
    sys.path[:0]=list(map(str,(*methods,replay,replay/"code",teacher,teacher/"code",reader)))
    package="experiments.pamf_lora_main"
    import experiments
    experiments.__path__[:0]=[str(p/"experiments") for p in (*methods,replay,teacher,reader)]
    for name in ("experiments",package,"experiments.cric_dura_comparison","experiments.pamf_unrolled_restore"):
        loaded=import_module(name)
        loaded.__path__=list(loaded.__path__)
    import_module(package).__path__[:0]=[str(p/"experiments"/"pamf_lora_main") for p in methods]

    import experiments
    experiments.__path__.append(str(roots/"pamf_stage2_inference_20261021_r01"/"experiments"))
    from experiments.pamf_lora_main import pawr_split_private_directions as v
    return v

import json
from torch import nn
from torch.nn import functional as F
import hybrid

HYBRID_RUN = "20261214-phase1-pawr-kri-hybrid-s2026122443-r02"
V18_RUN = "20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01"
SNRS = (20,10,5)
SEEDS = dict(wisig_awgn=2026122451, wisig_rayleigh=2026122452, lora_awgn=2026122453,
             lora_rayleigh=2026122454, kri=2026122455)
BASELINES = ("original","heads_only","practical_v18")
OUTPUTS = ("raw","dura","gain","reference","v18","reference_gain","active","dose")


def as_complex(a):
    if a.ndim==3:
        a=a[:,0]+1j*a[:,1]
    return torch.view_as_complex(hybrid.iq(a, "cpu").transpose(-1,-2).contiguous())


def rms(x):
    return x.abs().square().mean(-1,keepdim=True).clamp_min(1.e-12).sqrt()


def terrestrial(x, kind, snr, seed):
    # Independent fading per packet. Delays in native samples, mean tap power normalized.
    g=torch.Generator(device=x.device).manual_seed(seed)
    rand=lambda shape:torch.randn(shape,generator=g,device=x.device,dtype=x.dtype)
    if kind=="rayleigh":
        taps=rand((len(x),3))*x.real.new_tensor([.70,.22,.08]).sqrt()
        z=sum(taps[:,i:i+1]*F.pad(x,(delay,0))[:,:x.shape[1]] for i,delay in enumerate((0,2,5)))
    elif kind=="awgn":
        z=x
    else:
        raise ValueError(kind)
    y=z+rand(x.shape)*rms(z)*10.**(-snr/20.)
    return y,z


class Branches(nn.Module):
    def __init__(self,v,side):
        super().__init__()
        from experiments.pamf_r65_four_route.stage_polyphase import StageDistilled
        self.dura=StageDistilled()
        self.dual=v.q.dual
        self.long=side=="lora"
        if self.long:
            from experiments.pamf_lora_main import w24_native_training as native
            self.gain=native.task_model(None,"cuda")
            self.gain.core.innovation=native.spectral_innovation("frequency_inphase_native","cuda")
        else:
            self.gain=self.dual.WiSigRealGain()

    def forward(self,y):
        if self.long:
            gm,g,(obs,rot,level)=self.dual.lora_gain(self.gain,y)
            dm,d=self.dual.dura_forward(self.dura,obs.reshape(-1,256))[:2]
            dm,d=[self.dual.complex_from_frames(y,w.reshape_as(obs)-obs,rot,level) for w in (dm,d)]
        else:
            gm,g=self.gain(y)
            dm,d=self.dual.dura_forward(self.dura,y)[:2]
        return torch.stack((y,dm,d,gm,g),1)


def train_branches(v,net,clean,views,count,seed):
    generator=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3200,eta_min=2.e-5)
    for i in range(1,3201):
        idx=torch.randint(len(clean),(count,),generator=generator)
        k=torch.randint(len(views),(count,),generator=generator)
        y,x=views[k,idx].cuda(),clean[idx].cuda()
        opt.zero_grad(set_to_none=True)
        state=net(y)
        errors=[v.q.dual.simple_loss(w,y,x) for w in state.unbind(1)[1:]]
        loss=errors[1]+errors[3]+.2*(errors[0]+errors[2])
        loss.backward()
        for branch in (net.dura,net.gain):
            nn.utils.clip_grad_norm_(branch.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i==1 or i%400==0:
            print("BRANCH",i,[round(float(z.detach()),6) for z in errors],flush=True)
    net.eval().requires_grad_(False)


@torch.no_grad()
def direction_data(v,net,x,pairs,batch):
    values=[]
    for y,z in pairs:
        for obs,signal,clean in zip(y.split(batch),z.split(batch),x.split(batch),strict=True):
            inputs=v.p.cf.training_triplet(obs.cuda(),signal.cuda())
            states=net(inputs.flatten(0,1)).view(len(obs),3,5,-1)
            terms,_=v.p.cf.output_targets(states[:,:,(2,4)].transpose(1,2),clean.cuda())
            if not torch.isfinite(terms).all():
                raise ValueError("Invalid direction targets")
            values.append((states[:,:2].contiguous().cpu(),terms.cpu()))
    return [torch.cat(z) for z in zip(*values)]


def cues(t):
    # No side, class, query statistics, clean channel or SNR enters this comparator.
    ref=t[:,:1]
    normalized=t/rms(t)
    features=[]
    for z in (normalized,(t-ref)/rms(ref)):
        for lag in (1,2,5,16,20,32,64):
            a=(z[...,lag:]*z[...,:-lag].conj()).mean(-1)
            features.extend([a.real,a.imag])
        features += [z.abs().mean(-1),z.abs().std(-1),z.abs().amax(-1),rms(z).squeeze(-1)]
    return torch.cat(features,-1)


def pack(t):
    return dict(t=t,pair=t[:,(2,4)],allow=torch.ones(len(t),2,dtype=torch.bool,device=t.device))


@torch.no_grad()
def gates(v,net,nets,reader,clean,views,folds,batch,classes):
    samples=[]
    for view in views:
        for y,x,f in zip(view.split(batch),clean.split(batch),folds.split(batch),strict=True):
            t=net(y.cuda())
            data=pack(t)
            pseudo=reader(x.cuda()).argmax(1)
            sides=[]
            for k in range(2):
                arms,features,_=v.arm_data(data,k,nets)
                wave=v.probes(data["pair"][:,k],arms)
                logits=v.q.study.classified(reader,wave,64 if classes==10 else 256,classes)
                hit,margin=v.h.weak.labels(logits,pseudo)
                sides.append((features,v.targets(hit,margin),hit,data["allow"][:,k]))
            logits=v.q.study.classified(reader,t[:,(0,2,4)],batch,classes)
            hit,m=v.h.weak.labels(logits,pseudo)
            utility=.88*m/(2.+m.abs())+.12*hit.float()
            samples.append((*[torch.stack(z,1).cpu() for z in zip(*sides)],f,cues(t).cpu(),(utility[:,1:]-utility[:,:1]).cpu()))
        print("PROBES",len(samples),flush=True)
    joined=[torch.cat(z) for z in zip(*samples)]
    params,stats=v.fit(joined[:5])
    x,y=joined[-2:]
    # Train the packet reference comparison and raw bypass on the same four disjoint folds.
    # Clean examples explicitly teach zero damage without using the test split.
    clean_features=torch.cat([cues(net(t.cuda())).cpu() for t in clean.split(batch)])
    x=torch.cat([torch.cat([a,clean_features]) for a in x.chunk(2)])
    y=torch.cat([torch.cat([a,torch.zeros_like(a[:960])]) for a in y.chunk(2)])
    route=[]
    for f in range(4):
        take=folds.repeat(3)!=f
        route.append(v.d.r.paired_ridge(x.view(2,2880,-1)[:,take],y.view(2,2880,-1)[:,take],.25,False))
    return params,route,stats


@torch.no_grad()
def infer(v,net,nets,params,route,y):
    state=net(y)
    data=pack(state)
    predicted=v.d.r.estimate(route,cues(state),False)
    means=predicted.mean(-1)
    choice=means.argmax(1)
    ref=v.u.at(data["pair"],choice)
    active=v.u.at(means,choice)>0
    raw=[v.role_updates(data,k,nets,params) for k in range(2)]
    parts=v.d.select_role(tuple(z[0][:,2] for z in raw),choice)
    corrected=ref+parts.sum(2).flatten(-2)
    output=torch.where(active[:,None],corrected,y)
    dose=v.d.select_role(tuple(z[3][:,2] for z in raw),choice)
    return [y,state[:,2],state[:,4],ref,output],[choice,active,(dose*10000).round().long()*active]


def source(v,project,side,seed):
    if side=="kri":
        a=as_complex(np.load(project/"releases"/(HYBRID_RUN+"-release")/"source/U.npy"))
        order=torch.randperm(len(a),generator=torch.Generator().manual_seed(seed))
        return a[order[:1800]],a[order[1800:2760]],torch.arange(960)%4
    bank,ids,fit,rows,_=v.h.weak.roles(project,side)
    groups=v.d.old.p.s.fit_groups(fit,rows)
    return bank["clean"][ids.tolist()],fit["clean"][rows[(groups>=0).tolist()].tolist()],groups[groups>=0]


def original(v,project,side):
    d=v.d
    stack,gates=v.u.study.load(project,side)
    frame=d.old.p.s.parent_models(project,side)
    parent=d.f.load_parent(project,side)
    route=d.old.p.comparator(project,side)
    risk=v.h.z.frozen_risk(project,side)
    gate=d.pc.load_gate(project,side)
    control=v.q.compact.teacher(project,side)
    frozen=v.frozen(project,side)
    info=torch.load(project/"runs"/V18_RUN/side/"decisions.pt",weights_only=True,map_location="cpu")
    if info["side"]!=side or info["seed"]!=v.SEED:
        raise ValueError("Mismatched practical V18")
    params=v.c.deploy(info["params"],"cuda")
    def evaluate(y):
        data=d.r.grid(y,stack,gates[2],parent,frame)
        pred=d.old.routes(data,route,risk)[:,d.old.ROUTES.index(d.old.PRIMARY)]
        choice=d.pc.shifted_reference(data,pred,gate)
        ref=v.u.at(data["pair"],choice)
        pieces=[v.role_updates(data,k,frozen,params)[0][:,2] for k in (0,1)]
        output=ref+d.select_role(tuple(pieces),choice).sum(2).flatten(-2)
        return [data["raw"][:,int(side=="lora")],v.q.compact.forward(*control,y),
                torch.where(data["eligible"][:,None],output,y)]
    return evaluate

def source_pairs(project,clean,kind,seed,gate):
    if kind=="practical":
        x=np.asarray(clean.tolist(),dtype=np.complex64)
        n=4 if gate else 3
        return [tuple(as_complex(a) for a in hybrid.simulate(
            project,x,(200000 if gate else 100000)+j*8192,"kri8/run1").transpose(1,0,2)) for j in range(n)]
    levels=(20,5,20,5) if gate else SNRS
    return [terrestrial(clean,kind,snr,seed+100*j+(10000 if gate else 0)) for j,snr in enumerate(levels)]


def panels(project,side):
    if side=="kri":
        for d in (2,8,14,20,26,32,38,44,50,56,62):
            x=np.load(Path("target")/f"d{d}.npy",allow_pickle=False)
            assert x.shape==(4096,256)
            yield f"d{d}",as_complex(x)
    else:
        from experiments.pamf_lora_main import parallel_iq_formal as form
        if side=="wisig":
            for split,n in form.SPLITS.items():
                ids,select,m=form.wisig_inputs(project,split)
                assert len(ids)==n
                raw=np.load(m["clean_ref"],mmap_mode="r",allow_pickle=False)
                yield split,as_complex(raw[select])
        else:
            from experiments.pamf_lora_main.full_packet_views import native,target_contract
            target_contract(project/form.TARGET)
            for r in form.RX:
                yield r,as_complex(native(project/form.TARGET,r,2000))


def scenarios(project,side,kind,x,seed,index):
    yield "clean",x
    if side=="kri":
        clean=np.asarray(x.tolist(),dtype=np.complex64)
        for j,scene in enumerate(hybrid.SCENES):
            obs=hybrid.simulate(project,clean,1000000+index*100000+j*10000,"kri/run2",scene)
            yield scene,as_complex(obs[:,0])
    else:
        for j,snr in enumerate(SNRS):
            y,_=terrestrial(x,kind,snr,seed+500000+100*index+j)
            yield str(snr),y


@torch.no_grad()
def predict(project,side,kind,root,seed,reader,baseline,batch,recover):
    keys=OUTPUTS+(BASELINES if baseline else ())
    seen=[]
    for index,(name,x) in enumerate(panels(project,side)):
        for scenario,obs in scenarios(project,side,kind,x,seed,index):
            rows=[]
            for i,y in enumerate(obs.split(batch)):
                y=y.cuda()
                waves,values=recover(y)
                controls=baseline(y) if baseline else []
                z=torch.cat(waves+controls)
                if not z.isfinite().all():
                    raise ValueError("Nonfinite restored IQ")
                logits=torch.cat([reader(w.contiguous()) for w in z.split(2*batch)])
                if not logits.isfinite().all():
                    raise ValueError("Nonfinite classifier")
                ids=list(logits.argmax(1).view(len(waves)+len(controls),len(y)).unbind())
                rows.append(torch.stack(ids[:5]+values+ids[5:],1).cpu())
                if i%250==0:
                    print("PREDICT",name,scenario,i*batch,len(obs),flush=True)
            result=np.asarray(torch.cat(rows).tolist(),dtype=np.int16)
            assert result.shape==(len(x),len(keys))
            path=name+"_"+scenario
            with (root/(path+".npy")).open("xb") as f:
                np.save(f,result,allow_pickle=False)
            seen.append(path)
            print("FROZEN",path,len(x),flush=True)
    (root/"complete.json").write_text(json.dumps(dict(keys=keys,files=seen,side=side,kind=kind,
                                                      seed=seed,truth_access=False)))


def run(project,root,key):
    side=key.split("_")[0]
    kind=key.split("_")[1] if side!="kri" else "practical"
    seed=SEEDS[key]
    classes=dict(kri=16,wisig=6,lora=10)[side]
    if side=="kri":
        c=hybrid.initialize(project)
        encoder=hybrid.model(c,"cuda",16).id_backbone.encoder
        path=project/"runs"/HYBRID_RUN/"kri"
        assert json.loads((path/"hybrid.json").read_text())[-1]["epoch"]==50
        encoder.load_state_dict(torch.load(path/"hybrid.pt",map_location="cpu",weights_only=True))
        encoder.eval().requires_grad_(False)
        reader=lambda z:encoder(torch.stack((z.real,z.imag),1))
        v=setup(project)
        baseline=None
    else:
        v=setup(project)
        baseline=original(v,project,side)
        reader=v.q.dual.identity.reader(project,side)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net=Branches(v,side).cuda()
    batch=16 if side=="lora" else 96
    with torch.no_grad():
        smoke=torch.randn(4,8192 if side=="lora" else 256,device="cuda",dtype=torch.complex64)
        for w in list(net(smoke).unbind(1))+(baseline(smoke) if baseline else []):
            logits=reader(w.contiguous())
            assert logits.shape==(4,classes) and torch.isfinite(logits).all()
    print("SMOKE_PASS",key,flush=True)
    clean,gate,folds=source(v,project,side,seed)
    assert (len(clean),len(gate))==(1800,960)
    pairs=[(clean,clean),*source_pairs(project,clean,kind,seed,False)]
    train_branches(v,net,clean,torch.stack([p[0] for p in pairs]),4 if side=="lora" else 48,seed)
    torch.save(net.state_dict(),root/"branches.pt")
    values=direction_data(v,net,clean,pairs,max(4,batch//3))
    nets=[]
    for mode in ("decorrelated","local"):
        model,_=v.p.fit(values,mode,6 if side=="lora" else 24)
        torch.save(model.state_dict(),root/(mode+".pt"))
        nets.append(model)
    del pairs,values
    views=[p[0] for p in source_pairs(project,gate,kind,seed,True)]
    params,route,stats=gates(v,net,nets,reader,gate,views,folds,batch,classes)
    torch.save(dict(params=params,route=route,stats=stats,seed=seed,key=key),root/"decisions.pt")
    print("SOURCE_FROZEN",key,flush=True)
    deployed=v.c.deploy(params,"cuda")
    router=[tuple(w.cuda() for w in model) for model in route]
    recover=lambda y:infer(v,net,nets,deployed,router,y)
    predict(project,side,kind,root,seed,reader,baseline,batch,recover)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    if sys.argv[3].startswith("wisig_"):
        import subprocess
        subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("score.py")),sys.argv[2],sys.argv[1]],check=True)
