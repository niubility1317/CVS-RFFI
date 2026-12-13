"""Use the native scratch E20, then each row's own E30 and E50."""
from contextlib import contextmanager
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_repl_view_shuffle import source as pamf

from .model import port
from .plan import validate, check_prefix, RUN


@contextmanager
def installed(c, holder, enabled=True):
    from experiments.cric_dura_comparison import t1_model

    with pamf.installed(c, holder, enabled), port(
            t1_model, c['w24_input'], diagnostic=c.get('hard_pl_smoke', False)):
        yield


def train(c):
    if c.get('w24_packed'):
        from experiments.pamf_wisig_branch_style import source as matched
        return matched.train(c, validator=validate, installer=installed, prefix_checker=check_prefix)
    return pamf.train(c, validator=validate, installer=installed)


def smoke(runtime, train_configs):
    from experiments.pamf_wisig_branch_style import source as matched

    prefix = read(runtime['context'])['prefix']

    def diagnostic(config):
        return dict(validate(config), shared_prefix=prefix, branch_style_arm='time')

    def structure(net, c):
        ref = net.id_backbone.encoder
        count = sum(p.numel() for p in ref.w24.parameters())
        return pamf.assert_structure(net, c, added_parameters=count)

    def check(c, model):
        grad = model.id_backbone.encoder.w24.cls_head.weight.grad
        if grad is None or not float(grad.norm()) > 0:
            raise ValueError('Missing W24 head gradient')
        return dict(w24_gradient=float(grad.norm()), scratch_training=True)

    return matched.smoke(runtime, train_configs, validator=diagnostic, installer=installed,
                         structure=structure, extra_checks=check)


def load_reader(folder, contract, device):
    from experiments.cric_dura_comparison import f_model
    from experiments.pamf_repl_completion.source import load_reader as original

    done = read(Path(folder) / 'complete.json')
    c = validate(done['config'])
    for segment, end in zip(done['segments'], (20, 30, 50), strict=True):
        cfg = segment['config']
        prefix = c.get('w24_packed') and end == 20
        path = c['shared_prefix'] if prefix else str(Path(folder) / f'segment{end}')
        if (segment['folder'] != path or cfg['run_id'] != (RUN if prefix else c['run_id'])
                or any(cfg[k] != c[k] for k in ('row_id', 'w24_input', 'view_comparison'))
                or segment['U_truth_read'] or segment['head_fit_updates']):
            raise ValueError('Only the same W24 source trajectory is allowed')
    with pamf.seed_scope(), pamf.single_base(c, reader=True), port(f_model, c['w24_input']):
        return original(folder, contract, device)
