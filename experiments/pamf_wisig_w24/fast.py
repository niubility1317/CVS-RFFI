"""W24 REPL execution only. Retain six draws and the original loss routines."""
import torch

from experiments.cric_dura_comparison.f_model import PREFIX
from experiments.pamf_repl_completion.objectives import source_partners
from experiments.pamf_ssl_research.hard_pl_joint_objective import capture_joint
from experiments.pamf_ssl_research.hard_pl_mixstyle_objective import style_hooks
from experiments.pamf_ssl_research.u_gradprotect_objective import parameter_group, projected_gradients
from .model import joint


def grouped_projection(named, labeled, unlabeled, *, max_u_ratio):
    # Same three groups, FP64 sums and original one-sided projection. Launch
    # finite checks/reductions per group instead of per individual parameter.
    groups = {}
    for i, (name, _) in enumerate(named):
        if labeled[i] is not None or unlabeled[i] is not None:
            groups.setdefault(parameter_group(name), []).append(i)

    def flatten(values, indices):
        return torch.cat([(values[i] if values[i] is not None else
                           torch.zeros_like(named[i][1])).flatten() for i in indices])

    gl = [flatten(labeled, indices) for indices in groups.values()]
    gu = [flatten(unlabeled, indices) for indices in groups.values()]
    result, details = projected_gradients(list(zip(groups, gl)), gl, gu,
                                          max_u_ratio=max_u_ratio, group_fn=str)
    gradients = [None] * len(named)
    for indices, vector in zip(groups.values(), result, strict=True):
        parts = vector.split([named[i][1].numel() for i in indices])
        for i, part in zip(indices, parts, strict=True):
            gradients[i] = part.view_as(named[i][1])
    return tuple(gradients), details


def student_views(obj, student, ordinary, mixed, raw, domain, pseudo, accepted, rx):
    recipe = obj.c['hard_pl_mixstyle']
    n, device = len(raw), raw.device
    partner, valid = source_partners(pseudo, accepted, rx, obj.c['source_rxs'], 6, raw.dtype)
    alpha = torch.tensor(recipe['alpha'], device=device)
    mix = torch.distributions.Beta(alpha, alpha).sample((n, 1, 1))
    enabled = {key: bool(torch.rand((), device=device) < recipe['probability_per_level'])
               for key in recipe['levels']}
    obj.shared_plan = (partner, valid, mix, enabled)
    # Local donor indices: each copy may use donors only from the same view.
    rows = (partner[None] + n * torch.arange(6, device=device)[:, None]).flatten()
    x = torch.cat((ordinary, ordinary, mixed, mixed, raw, raw))
    observed, handles = {}, []
    smoke = bool(obj.c.get('hard_pl_smoke'))
    try:
        for key in recipe['levels']:
            def collect(module, args, output, key=key):
                observed[key] = output
            handles.append(student.get_submodule(PREFIX + key).register_forward_hook(collect))
        with style_hooks(student, PREFIX, recipe, rows, valid.repeat(6), mix.repeat(6, 1, 1),
                         force=smoke, enabled_by_level=enabled, prepend=True) as applied:
            with capture_joint(student.id_backbone.encoder) as captured:
                pred = student.forward_identity_only(x, domain_labels=domain.repeat(6))['tx_logits']
    finally:
        for handle in handles:
            handle.remove()
    if set(observed) != set(obj.contrast_anchors) or pred.shape != (6*n, 6):
        raise ValueError('Packed REPL view or feature coverage differs')
    maps = [{key: value[i*n:(i+1)*n] for key, value in observed.items()} for i in range(2)]
    logits = pred.chunk(6)
    a, b = captured[0].w24_pair
    for i in range(2):
        sl = slice(i*n, (i+1)*n)
        h = joint(a[sl], b[sl])
        if smoke:
            h.retain_grad()
            for m in maps[i].values():
                m.retain_grad()
        obj._joint_current.append((h, pseudo, accepted, rx))
        obj._rxe_current.append((h, logits[i], pseudo, accepted, rx, partner, valid))
    obj._joint_forward_index += 6
    obj._rxe_forward_index += 6
    obj.style_plan_calls += 1
    obj.style_calls += 6
    obj.style_seen += 6*n
    obj.style_eligible += 6*int(valid.sum())
    for name, amount in applied.items():
        obj.style_applied[name] += amount
    return maps, logits[:2], logits[2:]
