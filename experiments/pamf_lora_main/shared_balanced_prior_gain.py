"""Train the shared inline prior with pseudo-class-balanced source preservation."""

import argparse
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_spectral_retention import margin


SEED = 2026120187
RUN = f'20261201-phase1-shared-balanced-prior-gain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_balanced_prior_gain'
PANEL = base.ScreenPanel(RUN,'balanced_prior_gain',SEED+2,'rtl_7',1000,
    exclude_wisig_runs=(*inline.PANEL.exclude_wisig_runs,inline.RUN),
    wisig_rx='8-8',wisig_blind=7200,comparisons=('ungained_balanced_prior',))
STEPS = inline.STEPS


def fixed_proof(dataset):
    return dict(inline.fixed_proof(dataset),run_id=RUN,seed=SEED,
                sampling='equal confident source pseudo-class mass at natural within-class error frequency',
                source_risk='paired per-packet repair and retention averaged over accepted packets')


def balanced_draws(labels, accepted, clean, classes, count, generator):
    """Give every legal pseudo-class equal impaired draws over the fixed budget."""
    source_groups = tuple((accepted & ~clean & (labels==label)).nonzero().flatten() for label in range(classes))
    if any(len(group)==0 for group in source_groups):
        raise ValueError('Every registered pseudo-class needs accepted impaired source packets')
    schedule = torch.arange(count,device=labels.device)%classes
    schedule = schedule[torch.randperm(count,device=labels.device,generator=generator)]
    indices = torch.empty_like(schedule)
    for label,group in enumerate(source_groups):
        slots = (schedule==label).nonzero().flatten()
        samples = torch.randint(len(group),(len(slots),),device=labels.device,generator=generator)
        indices[slots] = group[samples]
    return indices, source_groups


def paired_source_loss(logits, output, anchor, clean, labels, accepted, baseline, clean_view):
    candidate = margin(logits,labels)
    correct_before = baseline>0
    retention = F.relu(baseline.clamp(0,.75)-candidate)*correct_before
    repair = (.25*F.softplus((.15-candidate)/.25))*(~correct_before)
    risk = ((3*retention+repair)*accepted).sum()/accepted.sum().clamp_min(1)
    power = packet_scale(anchor).flatten().square()
    edit_power = (output-anchor).abs().square().mean(-1)/power
    clean_phase = clean*learned.phase_to(clean,anchor)
    aligned_error = (output-clean_phase).abs().square().mean(-1)/power
    clean_cost = (edit_power*clean_view).sum()/clean_view.sum().clamp_min(1)
    return risk+.15*aligned_error.mean()+4*clean_cost+.1*edit_power.mean()


@torch.no_grad()
def check_source_path(packets,ids,dataset,reader,prepare,restore,*,encoder=inline.encode):
    sample = as_complex(packets[np.asarray(ids[:2])])
    *terms, action = encoder(sample,prepare)
    cached = Action(action.kernel,action.main,action.image)
    torch.testing.assert_close(cached(terms[1]),action(terms[1]),atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(cached.adjoint(terms[1]),action.adjoint(terms[1]),atol=2e-6,rtol=2e-6)
    restored = restore(*terms,cached)
    torch.testing.assert_close(restored,terms[0],atol=2e-6,rtol=2e-6)
    native_shape = (2,inline.native.NATIVE_LENGTH[dataset])
    if sample.shape!=native_shape or restored.shape!=native_shape or not torch.isfinite(reader(restored)).all():
        raise ValueError('Expected the same native IQ input and output with finite default-head readout')
    return native_shape


def fit(rt,dataset):
    started = monotonic()
    torch.manual_seed(SEED)
    packets,ids,reader,prepare,model,restore = inline.bind_restorer(rt,dataset)
    check_source_path(packets,ids,dataset,reader,prepare,restore)
    print('BALANCED_PRIOR_GAIN_SOURCE_SMOKE',dataset,'PASS',flush=True)
    bank, strata, positions = inline.replay(packets,ids,dataset,prepare,reader)
    label, accepted, baseline, clean_mask = bank[-4:]
    _, classes, _ = base.ROWS[dataset]
    random = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    batch = inline.previous.BATCH[dataset]
    quiet_per_step = batch//4
    impaired_per_step = batch-quiet_per_step
    draws, class_groups = balanced_draws(label,accepted,clean_mask,classes,STEPS*impaired_per_step,random)
    clean_positions = strata[-1]
    quiet_draws = clean_positions[torch.randint(len(clean_positions),(STEPS,quiet_per_step),
                                               device=DEVICE,generator=random)]
    batches = torch.cat((draws.reshape(STEPS,impaired_per_step),quiet_draws),1)
    group_sizes = [len(group) for group in class_groups]
    print('BALANCED_PRIOR_GAIN_SOURCE_GROUPS',dataset,group_sizes,flush=True)

    optimizer = torch.optim.AdamW(
        [{'params':model.prior.parameters(),'lr':1e-4},
         {'params':model.gain.parameters(),'lr':3e-4}],weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-5)
    for step,chosen in enumerate(batches, start=1):
        *terms,kernel,main,image,clean,y,known,base_margin,quiet = (item[chosen] for item in bank)
        restored = restore(*terms,Action(kernel,main,image))
        loss = paired_source_loss(reader(restored),restored,terms[0],clean,y,known,base_margin,quiet)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        prior_norm = torch.nn.utils.clip_grad_norm_(model.prior.parameters(),1.,error_if_nonfinite=True)
        gain_norm = torch.nn.utils.clip_grad_norm_(model.gain.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(prior_norm>0 and gain_norm>0)):
            raise FloatingPointError('Expected finite nonzero first-stage gradients')
        optimizer.step()
        schedule.step()
        if step==1 or step%100==0:
            print('BALANCED_PRIOR_GAIN_TRAIN',dataset,step,float(loss.detach()),float(prior_norm),float(gain_norm),flush=True)

    torch.cuda.synchronize()
    proof = fixed_proof(dataset)
    proof.update(params=sum(p.numel() for p in model.parameters()),
                 gain_params=sum(p.numel() for p in model.gain.parameters()),seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(),pseudo_labels=int(accepted.sum()),
                 impaired_eligible_by_pseudo_class=group_sizes,
                 impaired_draws_by_pseudo_class=torch.bincount(label[draws],minlength=classes).tolist(),
                 impaired_anchor_error_draws_by_pseudo_class=torch.bincount(
                     label[draws[baseline[draws]<=0]],minlength=classes).tolist(),
                 teacher_forward_samples=2*len(positions)+batch*STEPS+2)
    folder = Path(rt['run_root'])/'source'/dataset
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'source_positions.npy').open('xb') as handle:
        np.save(handle,positions,allow_pickle=False)
    torch.save(dict(proof=proof,weights=model.state_dict()),folder/'gain.pt')
    write(folder/'fit.json',proof)


def worker(runtime,dataset,phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered balanced-source row and GPU')
    numerical_policy()
    if phase=='fit':
        fit(rt,dataset)
    else:
        inline.predict_on_panel(rt,dataset,PANEL,fixed_proof)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime,(RUN,),MODULE)


def publish(repo,output,context,ssh_config,gpu,wisig_gpu):
    learned.publish_pipeline(repo,output,context,ssh_config,gpu,RUN,MODULE,PANEL.exclude_wisig_runs,
                             wisig_gpu=wisig_gpu,fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('dispatch').add_argument('runtime',type=Path)
    row = sub.add_parser('worker')
    row.add_argument('runtime',type=Path)
    row.add_argument('dataset',choices=tuple(base.ROWS))
    row.add_argument('phase',choices=('fit','predict'))
    launch = sub.add_parser('publish')
    for option in ('repo','output','context','ssh-config'):
        launch.add_argument('--'+option,type=Path,required=True)
    for option in ('gpu','wisig-gpu'):
        launch.add_argument('--'+option,type=int,required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
