"""Train one ten-family fusion rule and compare it on the fixed development IQ."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath
import shutil

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_cross_channel_screen as cross
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint as fingerprint
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint_run as prior
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as source
from experiments.pamf_lora_main import dura_real_gain_multifamily_fusion as model


RUNS = {'lora':'20261201-phase1-lora-multifamily-fusion-s2026120421-r01',
        'wisig':'20261201-phase1-wisig-multifamily-fusion-s2026120429-r01'}
SEEDS = {'lora':2026120421, 'wisig':2026120429}
STEPS = {'lora':1000, 'wisig':1080}


def expected(dataset):
    return dict(prior.coverage.expected(dataset),method='unified_multifamily_observable_trust',
                seed=SEEDS[dataset],steps=STEPS[dataset],
                trainable=['projected_real_gain_head','R17_all_priors','multifamily_iq_gate'],
                source_pairs_run=prior.coverage.RUNS[dataset],novel_source_namespace=model.NAMESPACE,
                waveforms=['received','real_gain','projected_native_output'],training_families=10,
                learned_global_trust=True,source_soft_margin_weight=.35)


def training_setup(original, *, anchor):
    restored = model.MultichannelFusion(original,anchor).to(base.DEVICE).eval()
    return restored, ((restored.head,4e-4),(original.physical.priors,2.5e-5),(restored.gate,8e-4))


@torch.no_grad()
def check_initial(model, received, *, dataset):
    output, _, _, trust = base.native_parts(model,received,dataset,routing=prior.projected.ROUTING)
    if not bool(output.isfinite().all()):
        raise FloatingPointError('Expected finite initial received-conditional fusion')
    torch.testing.assert_close(trust.sum(1),torch.ones(len(received),device=trust.device))
    torch.testing.assert_close(trust,model.starting_log_trust.exp().expand_as(trust))


def source_objective(waves, scores, clean_logits, old_iq, old_logits, *, anchor):
    value = prior.projected.source_objective(waves,scores,clean_logits,old_iq,old_logits,anchor=anchor)
    index = 0 if anchor=='real_gain' else 1
    return value + .35*source.soft_order_margin(scores[:2,index],clean_logits).amax(0).mean()


def panel(rt):
    dataset = rt['dataset']
    root = Path(rt['project'])/'runs'/cross.RUNS[dataset]
    result = read(root/'panel.json')
    if (result['status'],result['dataset'],result['count'],result['receiver'],result['seed'])!=(
            'FIXED_BEFORE_PREDICTION',dataset,cross.COUNTS[dataset],cross.RECEIVERS[dataset],cross.SEEDS[dataset]):
        raise ValueError('Expected the registered cross-family development panel')
    return result


def candidate(rt):
    dataset = rt['dataset']
    folder = Path(rt['run_root'])
    proof = read(folder/'fit.json')
    cp = torch.load(folder/'model.pt',map_location=base.DEVICE,weights_only=True)
    if proof!=cp['proof'] or any(proof.get(k)!=v for k,v in expected(dataset).items()):
        raise ValueError('Expected frozen ten-family source training')
    if len(proof['alternate_family_counts'])!=9 or any(n<=0 for n in proof['alternate_family_counts'].values()):
        raise ValueError('Incomplete nine-family supplement to Practical source views')
    original,source,ids,parent,teacher = base.bind_source(rt)
    restored = model.MultichannelFusion(parent,proof['source_anchor']).to(base.DEVICE).eval()
    restored.load_state_dict(cp['model'],strict=True)
    sample = original.joint.source_io.packet_arrays(source,ids[:2],dataset)

    def predict(raw):
        IQ = original.joint.as_complex(raw)
        fixed = base.native_parts(restored,IQ,dataset,routing=prior.projected.ROUTING)[0]
        return np.asarray(teacher(torch.cat((fixed,IQ))).argmax(1).tolist(),dtype=np.int16).reshape(2,len(IQ))
    return sample,predict,('candidate','direct')


def predict(rt):
    from experiments.pamf_lora_main.dura_real_gain_cross_channel_score import frozen

    dataset = rt['dataset']
    old = Path(rt['project'])/'runs'/cross.RUNS[dataset]
    root = Path(rt['run_root'])
    chosen,values = frozen(old,dataset)
    if chosen!=read(root/'panel.json'):
        raise ValueError('Prediction and comparison must use identical rows')
    cross.worker(rt,'candidate',load_candidate=candidate,observations=old)
    with np.load(root/'candidate.npz',allow_pickle=False) as actual:
        if not np.array_equal(actual['direct'],values['direct']):
            raise ValueError('Direct replay differs from existing same-row control')
    for name in ('dura.npz','dura-frozen.json','real_gain.npz','real_gain-frozen.json','received-frozen.json'):
        with (old/name).open('rb') as src,(root/name).open('xb') as dst:
            shutil.copyfileobj(src,dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    pub.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args = parser.parse_args()
    if args.action=='publish':
        d = args.dataset
        cache = PurePosixPath(prior.coverage.RUNS[d])
        before = PurePosixPath(cross.RUNS[d])
        names = ('state.json','received.npy','candidate.npz','dura.npz','real_gain.npz')
        required = (str(cache/'fit.json'),str(cache/'legal-source-pairs.pt'),*(str(before/x) for x in names))
        base.publish(args.repo,args.output,args.context,args.ssh_config,d,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=(cross.RUNS[d],),additional_sources=required)
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id']!=RUNS[d]:
        raise ValueError('Unexpected ten-family training run')
    anchor = prior.projected.ANCHORS[d]
    if args.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,panel,gpu_index=cross.GPUS[d])
    elif args.action=='predict':
        predict(rt)
    else:
        paired.fit(rt,smoke=args.action=='smoke',fit_contract=expected,
                   training_setup=partial(training_setup,anchor=anchor),branch_pair=prior.projected.branch_pair,
                   objective=partial(source_objective,anchor=anchor),check_initial=partial(check_initial,dataset=d),
                   prepare_source=partial(fingerprint.prepare_cache,replacement_view=model.second_source_view),
                   batch_sizes=prior.coverage.BATCH)


if __name__=='__main__':
    main()
