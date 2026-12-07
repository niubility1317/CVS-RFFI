"""Independently evaluate an observation-only denoiser with the exact R168 action."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .r168_branch_prefix_run import dispatch, pick
from .r168_observation_denoiser import ObservationHead, apply_pulse, apply_tone, ideal_dose, scale_iq
from .r168_shared_factorial import source_checkpoint
from .r168_shared_source_run import (
    BATCH, SIDES, VIEWS, bind_simulator, classify, evaluation_case, iq, panel, read, replay,
    scoring_reader, shared, write,
)
from .r168_shared_trainable import energy, solve
from .simulator_joint_restorer import SimulatorAction


SEED = 2026120755
DOSE_STEPS = 420
POWER_STEPS = 180
AUGMENTED = ("white_noise", "narrowband", "impulse", "mixed")
TESTS = (*VIEWS, *AUGMENTED)
MODES = ("raw", "exact_a_no_edit", "only_power", "tone", "pulse", "combined",
         "combined_power", "exact_a_exact_subtract")
DIAGNOSTICS = (
    "before_nmse", "tone_nmse", "pulse_nmse", "after_nmse",
    "inverse_before_nmse", "inverse_after_nmse", "relative_edit_rms",
    "nominal_power_absolute_error_db", "remaining_power_absolute_error_db",
    "tone_active", "pulse_active",
)


def injected(y, z, category, rng=None):
    """In the receiver frame, add novel independent traces after the registered base draw."""
    b, n = y.shape
    shape = (b, n)

    def rand(dims):
        return torch.rand(dims, device=y.device, generator=rng)

    def normal():
        return torch.randn(shape, device=y.device, generator=rng)

    scale = scale_iq(z)
    tone_on = ((category == 2) | (category == 4))[:, None]
    pulse_on = ((category == 3) | (category == 4))[:, None]
    white_on = ((category == 1) | (category == 4))[:, None]
    time = torch.arange(n, device=y.device)
    frequency = .86 * rand((b, 1)) - .43
    tone_phase = 2*torch.pi*(frequency*time + rand((b,1)))
    tone_amp = (.25 + .65*rand((b,1))) * scale * tone_on
    tone = torch.polar(tone_amp.expand_as(tone_phase), tone_phase)
    location = (rand(shape) < (.005 + .009*rand((b,1)))) & pulse_on
    phase = 2*torch.pi*rand(shape)
    pulse_amp = (1.2 + 4.*rand(shape)) * scale * location
    pulse = torch.polar(pulse_amp,phase)
    white = torch.complex(normal(),normal()) * ((.22+.50*rand((b,1)))*scale*white_on/np.sqrt(2.))
    base = torch.where((category==0)[:,None],z,y)
    return base+tone+pulse+white, tone, pulse


def partition(parent, side):
    with np.load(parent/f"{side}-source-u.npz",allow_pickle=False) as data:
        x, pair, z = tuple(iq(data[f"arr_{i}"]) for i in range(3))
    n = shared.WIDTH[side]
    if (x.shape, pair.shape, z.shape) != ((320,n),(320,2,n),(320,n)):
        raise ValueError("The fixed legal U source views are incomplete")
    groups=np.arange(320).reshape(5,64)
    return pick((pair,z),groups[:,:48].reshape(-1)), pick((pair,z),groups[:,48:].reshape(-1))


def make_examples(rows, step, rng=None):
    pair, z = rows
    category = (torch.arange(len(z),device=z.device)+step) % 6
    y,tone,pulse = injected(pair[:,step % 2],z,category,rng)
    return y,z,tone,pulse,category


def waveform_objective(head, y, tone_truth, pulse_truth):
    tones,tone_dose=head.tone(y)
    pulse,pulse_dose=head.pulse(y)
    t=ideal_dose(tones,tone_truth[:,None,:],(-1,))
    p=ideal_dose(pulse,pulse_truth)
    tone_loss=((tone_dose-t).square()*(1+3*t)).mean()
    has_pulse=(pulse_truth.abs()>0.).float()
    pulse_loss=((pulse_dose-p).square()*(1+20*has_pulse)).mean()
    return tone_loss+pulse_loss


def measurements(head,y,thresholds):
    t=apply_tone(y,*head.tone(y),thresholds[0])
    p=apply_pulse(y,*head.pulse(y),thresholds[1])
    return t,p


@torch.no_grad()
def calibrate(head,hold,side):
    scores={name:[] for name in ("tone","pulse")}
    for mode,name,target_category in ((head.tone,"tone",2),(head.pulse,"pulse",3)):
        rng=torch.Generator(device=hold[0].device).manual_seed(SEED+2)
        apply = apply_tone if name=="tone" else apply_pulse
        best=(0.,None,0)
        candidate_rows=[]
        for start in range(0,len(hold[1]),BATCH):
            pack=tuple(t[start:start+BATCH] for t in hold)
            for k in (0,1,2,3,4,5):
                group=torch.full((len(pack[1]),),k,device=hold[1].device)
                y,_,_=injected(pack[0][:,0],pack[1],group,rng)
                candidate_rows.append((y,pack[1],*mode(y),k))
        for cut in (.15,.25,.35,.45,.55,.65,.75,.85,.95):
            utility,total,clean_active=0.,0,0
            for y,z,candidate,weight,k in candidate_rows:
                edit,active=apply(y,candidate,weight,cut)
                if k==0:
                    clean_active+=int(active.sum())
                else:
                    error=(energy(y-z)-energy(y-edit-z))/energy(y).clamp_min(1e-6)
                    improvement=error.clamp_min(0.)
                    harm=(-error).clamp_min(0.)
                    positive_weight=1. if k in (target_category,4) else .1
                    utility+=float((positive_weight*improvement-2*harm).sum())
                    total+=int(active.sum())
            scores[name].append(dict(threshold=cut,utility=utility,active=total,clean_active=clean_active))
            if clean_active==0 and utility>best[0]:
                best=(utility,cut,total)
        print("SOURCE_GATE",side,name,best,flush=True)
        scores[name+"-selected"]=dict(threshold=best[1],utility=best[0],active=best[2])
    limits=tuple(float("inf") if scores[k+"-selected"]["threshold"] is None else
                 scores[k+"-selected"]["threshold"] for k in ("tone","pulse"))
    return limits,scores


def power_loss(head,y,z,thresholds,step):
    with torch.no_grad():
        (tone,_),(pulse,_)=measurements(head,y,thresholds)
        if step%3==0:
            edit=torch.zeros_like(y)
        else:
            edit=tone+pulse
        target=(energy(y-edit-z)/energy(y).clamp_min(1e-7)).clamp(1e-6,.8).log()
    _, predicted=head.power(y,edit)
    return (predicted-target).square().mean()


@torch.no_grad()
def smoke(rt,side,head):
    base,ids,_=shared.source_access(rt,Path(rt["project"]),side)
    reader=scoring_reader(rt,side)
    y=iq(replay.protocol.original.packets(base,ids[:2],side))
    (tone,_),(pulse,_)=measurements(head,y,(float("inf"),float("inf")))
    if not torch.equal(y,y-tone-pulse):
        raise ValueError("Both disabled edit heads must preserve native IQ")
    classify(reader,y-tone-pulse,side)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS",side,y.shape[-1],flush=True)


def fit(rt,side):
    bind_simulator(rt)
    parent=source_checkpoint(rt)
    root=Path(rt["run_root"])/side
    torch.manual_seed(SEED)
    head=ObservationHead().cuda()
    smoke(rt,side,head.eval())
    head.train()
    training,hold=partition(parent,side)
    rng=np.random.default_rng(SEED)
    opt=torch.optim.AdamW([*head.tone_head.parameters(),*head.pulse_head.parameters()],lr=.0015,weight_decay=1e-4)
    seen=set()
    begin=perf_counter()
    for step in range(DOSE_STEPS):
        ids=rng.choice(len(training[1]),BATCH+2,replace=False)
        seen.update(ids.tolist())
        y,_,tone,pulse,_=make_examples(pick(training,ids),step)
        value=waveform_objective(head,y,tone,pulse)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite directional loss")
        value.backward()
        opt.step()
        if step==0 or (step+1)%60==0:
            print("SOURCE_DIRECTION",side,step+1,float(value.detach()),flush=True)
    head.eval()
    thresholds,calibration=calibrate(head,hold,side)
    opt=torch.optim.AdamW(head.power_head.parameters(),lr=.002,weight_decay=1e-4)
    for step in range(POWER_STEPS):
        ids=rng.choice(len(training[1]),BATCH+2,replace=False)
        seen.update(ids.tolist())
        y,z,*_=make_examples(pick(training,ids),step)
        value=power_loss(head,y,z,thresholds,step)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite post-edit variance loss")
        value.backward()
        opt.step()
        if step==0 or (step+1)%60==0:
            print("SOURCE_VARIANCE",side,step+1,float(value.detach()),flush=True)
    with (root/"model.pt").open("xb") as out:
        torch.save(head.state_dict(),out)
    write(root/"fit.json",dict(status="WEIGHTS_FROZEN",commit=rt["code_commit"],direction_steps=DOSE_STEPS,
          power_steps=POWER_STEPS,used=len(seen),held=len(hold[1]),seconds=perf_counter()-begin,
          parameter_count=sum(p.numel() for p in head.parameters()),calibration=calibration,
          source_v_reads=0,source_truth_reads=0,target_reads=0))
    print("WEIGHTS_FROZEN",side,flush=True)


@torch.no_grad()
def predict(rt,side):
    bind_simulator(rt)
    root,project=Path(rt["run_root"])/side,Path(rt["project"])
    info=read(root/"fit.json")
    if info["status"]!="WEIGHTS_FROZEN" or info["commit"]!=rt["code_commit"]:
        raise ValueError("Expected the fixed source-only denoiser")
    head=ObservationHead().cuda().eval()
    head.load_state_dict(torch.load(root/"model.pt",weights_only=True))
    limits=tuple(info["calibration"][k+"-selected"]["threshold"] for k in ("tone","pulse"))
    limits=tuple(float("inf") if p is None else p for p in limits)
    shared.source_access(rt,project,side)
    reader=scoring_reader(rt,side)
    ids,rx,day=panel(project,side)
    original,render=replay.replay_inputs(project,side,ids,rx,day,with_action=True)
    rng=torch.Generator(device="cuda").manual_seed(SEED+3)
    scenarios,metrics=[],[]
    for view in TESTS:
        labels,changes=[],[]
        source_view=view if view in VIEWS else "practical_low_suburban"
        for start in range(0,len(ids),BATCH):
            positions=range(start,min(start+BATCH,len(ids)))
            values=[evaluation_case(original[i],source_view,lambda i=i:render(i,source_view),side) for i in positions]
            clean,y,z=(iq(np.stack([row[i] for row in values])) for i in range(3))
            true=SimulatorAction.pack([row[3] for row in values],y.device)
            if view in AUGMENTED:
                groups=torch.full((len(y),),1+AUGMENTED.index(view),device=y.device)
                y,_,_=injected(y,z,groups,rng)
            (tone,active_tone),(pulse,active_pulse)=measurements(head,y,limits)
            final=y-tone-pulse
            nominal,_=head.power(y,torch.zeros_like(y))
            remain,_=head.power(y,tone+pulse)
            zero=y.real.new_zeros((len(y),1))
            raw_inverse=solve(y,true,zero)
            tone_only=solve(y-tone,true,zero)
            pulse_only=solve(y-pulse,true,zero)
            combined=solve(final,true,zero)
            outputs=(y,raw_inverse,solve(y,true,nominal),tone_only,pulse_only,combined,
                     solve(final,true,remain),solve(z,true,zero))
            labels.append(np.stack([classify(reader,x,side) for x in outputs]))
            limit=energy(z).clamp_min(1e-7)
            errors=tuple(energy(signal-z) for signal in (y,y-tone,y-pulse,final))
            inverse0=energy(raw_inverse-clean)/energy(clean).clamp_min(1e-7)
            inverse1=energy(combined-clean)/energy(clean).clamp_min(1e-7)
            change=energy(tone+pulse).sqrt()/scale_iq(y)
            floor=energy(y).clamp_min(1e-7)*1e-6
            power_errors=tuple(10*(p.maximum(floor).log10()-truth.maximum(floor).log10()).abs()
                               for p,truth in ((nominal,errors[0]),(remain,errors[-1])))
            cols=(*(e/limit for e in errors),inverse0,inverse1,change,*power_errors,
                  active_tone[:,None],active_pulse[:,None])
            changes.extend(torch.cat(cols,-1).tolist())
        scenarios.append(np.concatenate(labels,axis=1))
        metrics.append(changes)
        print("SOURCE_VIEW_FROZEN",side,view,len(ids),flush=True)
    with (root/"predictions.npz").open("xb") as out:
        np.savez(out,ids=ids,rx=rx,day=day,decisions=scenarios,diag=metrics)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root,project=Path(rt["run_root"]),Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or read(root/"state.json")["status"]!="PREDICTIONS_FROZEN":
        raise ValueError("Only the independent scorer can join truth after both prediction files freeze")
    frozen={}
    for side in SIDES:
        with np.load(root/side/"predictions.npz",allow_pickle=False) as data:
            frozen[side]=[data[k] for k in ("ids","rx","day","decisions","diag")]
        ids,rx,day,labels,diag=frozen[side]
        if (labels.shape,diag.shape)!=((len(TESTS),len(MODES),len(ids)),
                                       (len(TESTS),len(ids),len(DIAGNOSTICS))):
            raise ValueError("Incomplete source matrix")
        if not np.isfinite(diag).all() or not all(np.array_equal(a,b) for a,b in zip(
                (ids,rx,day),panel(project,side),strict=True)):
            raise ValueError("Invalid native data or order")
    rng=np.random.default_rng(SEED+4)
    scored={}
    for side,(ids,rx,day,labels,diag) in frozen.items():
        truth=source_truth(project,side,ids,rx)
        hits=labels==truth
        rows=[np.flatnonzero(rx==key) for key in np.unique(rx)]
        draws=np.concatenate([rng.choice(row,(2000,len(row))) for row in rows],axis=1)
        def summarize(select):
            h=hits[select]
            d=diag[select]
            entries={}
            for j,mode in enumerate(MODES):
                delta=h[:,j].astype(np.int8)-h[:,1]
                interval=np.quantile(100*delta.mean(0)[draws].mean(-1),[.025,.975]).tolist()
                entries[mode]=dict(correct=int(h[:,j].sum()),net=int(delta.sum()),fixed=int((delta>0).sum()),
                                   harmed=int((delta<0).sum()),ci95_pp=interval)
            medians=dict(zip(DIAGNOSTICS[:-2],np.median(d[:,:,:-2],axis=(0,1)).tolist()))
            return dict(n=int(h.shape[0]*h.shape[-1]),modes=entries,median=medians,
                        tone_active=int(d[:,:,-2].sum()),pulse_active=int(d[:,:,-1].sum()))
        scored[side]=dict(cases={view:summarize([i]) for i,view in enumerate(TESTS)},
                          practical=summarize(slice(1,len(VIEWS))))
    write(root/"scores.json",dict(status="SOURCE_SCORED",truth_last=True,target_reads=0,results=scored))
    print("DENOISE_TRUTH_LAST_COMPLETE",len(SIDES),len(TESTS),len(MODES),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("dispatch","fit","predict","score"))
    parser.add_argument("runtime",type=Path)
    parser.add_argument("side",nargs="?",choices=SIDES)
    args=parser.parse_args()
    rt=read(args.runtime)
    if args.stage=="dispatch":
        dispatch(args.runtime,rt)
    elif args.stage=="score":
        score(rt)
    else:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        {"fit":fit,"predict":predict}[args.stage](rt,args.side)


if __name__=="__main__":
    main()
