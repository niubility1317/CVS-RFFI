"""Source-only feature distillation through the registered frozen heads."""

import importlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_projected_output_run as projected
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as balanced
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as source_run


RANK = 4
FEATURE_WEIGHT = .5


class FingerprintTeacher:
    def __init__(self, both):
        self.both = both

    def __call__(self, signal):
        return self.both(signal)[0]

    def packed(self, signal):
        logits, features = self.both(signal)
        return torch.cat((logits,features.flatten(1)),dim=1)


def source_teacher(rt, dataset, device):
    # The parent has already activated its exact dataset-specific archive in this process.
    from experiments.pamf_lora_main import shared_practical_urban_run as original

    project = Path(rt['project'])
    if dataset == 'lora':
        release = project/'releases'/f'{original.LORA_GAIN}-release'
        original.activate_wisig_archive(release)
        original.activate_wisig_archive(Path(read(release/'runtime.json')['w24_release_root']))
        from experiments.pamf_lora_main import w24_joint_pamf as joint

        parent = read(project/'runs'/original.LORA_GAIN/'frequency_inphase_native'/'fit-inputs.json')
        _, reader, _, tracker = joint.boot(parent, device)
        reader.eval().requires_grad_(False)
        tracker.eval().requires_grad_(False)

        def both(signal):
            cpu = np.from_dlpack(signal.detach().contiguous().cpu())
            exact = joint.received_aperture(cpu,device)
            if signal.requires_grad:
                surrogate,_ = joint.normalize_aperture(tracker.aperture(signal))
                exact = original.exact_forward_surrogate(exact,surrogate)
            logits, features = reader(exact)
            return logits, features
    else:
        native = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
        runtime = read(project/'releases'/original.REFERENCE/'runtime.json')
        reader = native.tri.reader_factory(runtime).eval().requires_grad_(False)

        def both(signal):
            features = reader.features(native.as_iq(signal))
            return reader.classify_features(features),features
    return FingerprintTeacher(both)


def nuisance_coordinates(features, per_group, rank):
    """Fit source receiver/date mean directions without knowing any TX."""
    if features.ndim != 2 or len(features) % per_group or not bool(features.isfinite().all()):
        raise ValueError('Expected finite clean fingerprints in source session order')
    center = features.mean(0)
    spread = features.std(0,unbiased=False)
    spread = spread.clamp_min((.1*spread.mean()).clamp_min(1e-6))
    z = (features-center)/spread
    session_means = z.unflatten(0,(-1,per_group)).mean(1)
    centered = session_means-session_means.mean(0)
    _, singular, basis = torch.linalg.svd(centered.cpu(),full_matrices=False)
    keep = min(rank,len(session_means)-1,int((singular>1e-6).sum()))
    return center, spread, basis[:keep].to(features.device).contiguous()


def projected_features(features, center, spread, nuisance):
    standardized = (features-center)/spread
    return standardized - ((standardized@nuisance.T)@nuisance)


def feature_error(actual, reference):
    distance = (actual-reference).square().mean(-1)
    reference_power = reference.square().mean(-1).clamp_min(.1)
    return distance/(distance+reference_power)


def checked_pair_cache(rt, ids, proof, *, memory_map=False):
    dataset = rt['dataset']
    folder = Path(rt['project'])/'runs'/source_run.RUNS[dataset]
    receipt = read(folder/'fit.json')
    if any(receipt.get(k)!=v for k,v in source_run.expected(dataset).items()):
        raise ValueError('Expected the previously verified source-only pair cache')
    cache = torch.load(str(folder/'legal-source-pairs.pt'),map_location='cpu',weights_only=True,mmap=memory_map)
    n, per, group_count = (proof[key] for key in ('source_U','source_per_session','source_sessions'))
    packet_width = 8192 if dataset=='lora' else 256
    physical = np.asarray(cache['physical_u_rows'],dtype=np.int64)
    split = np.repeat(np.arange(group_count),per)
    if (physical.shape!=(n,) or len(np.unique(physical))!=n or not np.isin(physical,np.asarray(ids)).all()
            or not np.array_equal(cache['source_group_rows'],split) or cache['namespace']!=balanced.NAMESPACE):
        raise ValueError('Source cache order or legal source U identity differs')
    clean,left,right = (cache[name] for name in ('clean','left','right'))
    if any(x.shape!=(n,packet_width) or x.dtype!=torch.complex64 for x in (clean,left,right)):
        raise ValueError('Expected cached native source pairs')
    return cache, (clean,left,right), physical, split


@torch.no_grad()
def prepare_cache(rt, original, source, ids, model, teacher, *, batch, smoke, proof, replacement_view=None):
    dataset = rt['dataset']
    n, per, group_count = (proof[key] for key in ('source_U','source_per_session','source_sessions'))
    cache, (clean,left,right), physical, split = checked_pair_cache(rt,ids,proof)
    logits = cache['clean_logits']
    if logits.shape!=(n,10 if dataset=='lora' else 6) or logits.dtype!=torch.float32:
        raise ValueError('Expected cached scores from the frozen registered source reader')
    if smoke:
        take = list(range(0,n,per))[:batch]
        idx = torch.tensor(take,dtype=torch.long)
        clean,left,right,logits = (x.index_select(0,idx) for x in (clean,left,right,logits))
        physical, split = physical[take],split[take]
        schedule = np.arange(batch).reshape(1,batch)
    else:
        schedule = balanced.balanced_schedule(group_count,per,proof['steps'],batch,np.random.default_rng(proof['seed']))
    if replacement_view is not None:
        right = replacement_view(rt,clean,physical,split,cache['source_groups'],proof,smoke=smoke)
    clean,left,right,logits = (x.to(base.DEVICE) for x in (clean,left,right,logits))
    probe = original.parent.cache.source_contract(rt,dataset)['readout_batch']
    count = min(probe,len(clean))
    torch.testing.assert_close(teacher(clean[:count]),logits[:count],atol=1e-5,rtol=1e-5)
    base.native_parts(model,left[:batch],dataset)
    print('VERIFIED_EXISTING_SOURCE_PAIR_CACHE',dataset,len(clean),flush=True)
    return clean,left,right,logits,probe,schedule


@torch.no_grad()
def training_readout(teacher, clean, probe, proof, *, smoke):
    embeddings = torch.cat([teacher.both(part)[1].flatten(1) for part in clean.split(probe)])
    per_group = 1 if smoke else proof['source_per_session']
    coordinates = nuisance_coordinates(embeddings,per_group,RANK)
    reference = projected_features(embeddings,*coordinates)
    anchor = proof['source_anchor']
    branch = 0 if anchor=='real_gain' else 1
    nclasses = 10 if proof['dataset']=='lora' else 6
    proof.update(frozen_fingerprint_dimension=embeddings.shape[1],receiver_nuisance_rank=coordinates[-1].shape[0])
    print('SOURCE_FINGERPRINT_NUISANCE_RANK',coordinates[-1].shape[0],embeddings.shape[1],flush=True)

    def compare(waves, packed, labels, old_iq, old_logits, rows):
        logits, features = packed[...,:nclasses], packed[...,nclasses:]
        primary = projected.source_objective(waves,logits,labels,old_iq,old_logits,anchor=anchor)
        restored = projected_features(features[:2,branch],*coordinates)
        error = feature_error(restored,reference.index_select(0,rows))
        return primary + FEATURE_WEIGHT*(.5*error.mean()+.5*error.amax(0).mean())

    return teacher.packed,compare
