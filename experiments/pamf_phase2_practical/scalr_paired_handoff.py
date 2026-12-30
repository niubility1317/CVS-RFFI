"""One immutable SCALR registration prefix. Expose evidence, not a rejection threshold."""
from pathlib import Path
import numpy as np

from .milkr.scalr_pagr_fusion import Dual
from .milkr.scalr_paired_metric import Transfer, labels
from .milkr.scalr_pool_steer import Steering
from .milkr.scalr_continuity import Continuity
from .milkr.scalr_trust import Trust
from .milkr.scalr_stacking import Stacking
from .milkr.scalr_memory import Memory
from .milkr.scalr_corroboration import Corroboration, Guarded
from .milkr.scalr_background import Background
from .milkr.scalr_spectral_domain import SpectralDomain
from .milkr.scalr_prefix_evidence import PrefixEvidence
from .milkr.scalr_originals import Originals


def load(dual_dir, metric_dir, *, n, split_id, steering_dir=None, continuity_dir=None, trust_dir=None, stack_dir=None, memory_dir=None, witness_dir=None, guarded_dir=None, background_dir=None, spectral_dir=None, prefix_dir=None, originals_dir=None):
    """Directories are the receiver leaves, e.g. run/open/aligned/1-20. No query I/O."""
    if n not in (0, 5, 10, 20) or (continuity_dir is not None and steering_dir is None):
        raise ValueError("Incomplete registration prefix")
    if trust_dir is not None and continuity_dir is None:
        raise ValueError("Missing continuity prefix")
    if stack_dir is not None and trust_dir is None:
        raise ValueError('Missing trust prefix')
    if memory_dir is not None and stack_dir is None:
        raise ValueError('Missing stack prefix')
    matching = sum(k is not None for k in (witness_dir,guarded_dir,background_dir,spectral_dir,prefix_dir,originals_dir))
    if matching>1:
        raise ValueError('Select one matching policy')
    if matching and memory_dir is None:
        raise ValueError('Missing historical prefix')
    pair = Dual.load(Path(dual_dir), n)
    names, _, _ = labels(pair)
    for bank, kind in ((pair.raw, 'S0Q0'), (pair.restored, 'PGT2_F')):
        h = bank.methods[-1]
        if h.path != kind or h.version != f'aligned/{kind}/{split_id}' or len(names) != n+6:
            raise ValueError("Wrong registration, alignment or physical path")
    model = Transfer.load(Path(metric_dir)/f'metric-{n}.npz', pair)
    if steering_dir is not None:
        model = Steering.load(Path(steering_dir)/f'steer-{n}.npz', model)
    if continuity_dir is not None:
        model = Continuity.load(Path(continuity_dir)/f'continuity-{n}.npz', model)
    if trust_dir is not None:
        model = Trust.load(Path(trust_dir)/f'trust-{n}.npz', model)
    if stack_dir is not None:
        model = Stacking.load(Path(stack_dir)/f'stack-{n}.npz',model)
    if memory_dir is not None:
        model = Memory.load(Path(memory_dir)/f'memory-{n}.npz', model)
    if witness_dir is not None:
        model = Corroboration.load(Path(witness_dir)/f'corroborate-{n}.npz', model)
    if guarded_dir is not None:
        model = Guarded.load(Path(guarded_dir)/f'guarded-{n}.npz', model)
    if background_dir is not None:
        model = Background.load(Path(background_dir)/f'background-{n}.npz',model)
    if spectral_dir is not None:
        model = SpectralDomain.load(Path(spectral_dir)/f'spectral_domain-{n}.npz',model)
    if prefix_dir is not None:
        model = PrefixEvidence.load(Path(prefix_dir)/f'prefix_evidence-{n}.npz',model)
    if originals_dir is not None:
        model = Originals.load(Path(originals_dir)/f'originals-{n}.npz',model)
    return model


def prepare(model, *, cached=False):
    """Prepare an R114 or R117 signature-preserving single-packet readout."""
    from .milkr.scalr_runtime import Prepared
    return Prepared.prepare(model,cached=cached)


def _transfer(model):
    from .milkr.scalr_runtime import Prepared
    if isinstance(model, Prepared):
        model = model.registration
    if isinstance(model, Corroboration):
        model = model.previous
    if isinstance(model, Memory):
        model = model.previous
    if isinstance(model, Stacking):
        model = model.previous
    if isinstance(model, Trust):
        model = model.previous
    tr = model.previous if isinstance(model, Continuity) else model
    return tr.parent if isinstance(tr, Steering) else tr


def candidates(model, raw, restored, *, raw_prefixes=None):
    """A query is a single aligned packet, through two frozen PAMF paths."""
    out = (model.predict_one(raw, restored) if raw_prefixes is None else
           model.predict_one(raw, restored, raw_prefixes=raw_prefixes))
    names = tuple(out['classes'])
    s, r, p = (np.asarray(out[k]) for k in ('scores', 'raw', 'restored'))
    d = out['distances']
    if any(v.shape != (len(names),) or not np.isfinite(v).all() for v in (s, r, p, d)):
        raise ValueError('Invalid per-class evidence')
    def rank(v):
        return tuple(sorted(range(len(names)), key=lambda j: (-float(v[j]), names[j])))
    order, old, rec = rank(s), rank(r), rank(p)
    bank = _transfer(model)
    history = bank.base.raw.methods
    cut = len(history[-2].names) if len(history)>1 else None
    gap = None if cut is None else float(s[:cut].max()-s[cut:].max())
    return dict(out, classes=names, candidate_order=order, winner=names[order[0]],
                raw_winner=names[old[0]], restored_winner=names[rec[0]], agree=old[0]==rec[0],
                raw_scores=r, restored_scores=p, local_distances=d,
                distance_kind='joint_residual_whitened_chord',
                group_gap=out['group_margin'], arrival_start=cut, arrival_gap=gap, rejection_enabled=False)


def observed_candidates(model, iq, *, reader, bridge, net, source_classes):
    """The PAGR network and PAMF reader are already frozen. No receiver state update."""
    from .scalr_dual import mapped
    from .milkr.prior_fusion import head_columns
    if iq.shape != (2,256) or iq.dtype != np.float32 or not np.isfinite(iq).all():
        raise ValueError("Expected one finite float32 received packet")
    bank = _transfer(model)
    columns = head_columns(list(source_classes), list(bank.base.raw.methods[0].names))
    return candidates(model, *mapped(reader, bridge, net, columns, iq[None], 1))


def verified_nomination(decision, scores, *, classes, split_id, retain_membership=False, both_required=False):
    """Consume one packet's frozen R182 locked_clipped scores, aligned by class name.

    This is a downstream handoff. The caller owns the verifier. No update or
    selection on ground truth is possible here. All modes use the same zero threshold.
    """
    if retain_membership and both_required:
        raise ValueError('Select one verification policy')
    names = tuple(classes)
    v = np.asarray(scores,dtype=float)
    if (names!=tuple(decision['classes']) or v.shape!=(len(names),) or not np.isfinite(v).all()
            or not decision['coordinate_version'].startswith(f'aligned/S0Q0/{split_id}/')):
        raise ValueError('Mismatched per-name verification')
    reference,proposed = decision['raw_winner'],decision['winner']
    a,b = float(v[names.index(reference)]),float(v[names.index(proposed)])
    nominated = proposed
    if retain_membership and not (a>=0 and b>=0):
        nominated = reference
    score = min(a,b) if both_required else (a if retain_membership else b)
    return dict(identity=nominated if score>=0 else None,accepted=score>=0,
                identity_score=float(v[names.index(nominated)]),membership_score=score,
                reference=reference,proposed=proposed,
                switched=bool(score>=0 and reference!=nominated),
                policy='both_required' if both_required else ('verified_switch' if retain_membership else 'native'))
