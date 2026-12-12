"""STAR B full-IQ acceleration. Evaluation always uses the original FP32 encoder."""
from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from experiments.star_pamf_practical import training as star
from experiments.star_pamf_practical.view_bn import encode_view, view_context
from . import star_b_iq8192_e200 as reference
from . import native_iq_sdg_b32 as runner

RUN = '20261212-phase1-lora-star8192-fast-e200-pl095-s2026092702-r01'
POOL_RUN = '20261212-phase1-lora-star8192-pool128-fast-e200-pl095-s2026092702-r01'


def complex_conv(layer, x):
    """One real convolution with the original tied real/imaginary parameters."""
    a, b = layer.conv_re, layer.conv_im
    weights = torch.cat((torch.cat((a.weight, -b.weight), 1),
                         torch.cat((b.weight, a.weight), 1)))
    # Both calls to each real convolution in ComplexConv include their bias.
    bias = torch.cat((a.bias - b.bias, a.bias + b.bias))
    return F.conv1d(x, weights, bias)


def pair_max(x):
    # Stride-two max pooling, retaining the first winner on a tie.
    n = x.shape[-1] // 2 * 2
    a, b = x[..., :n:2], x[..., 1:n:2]
    return torch.where(b > a, b, a)


@contextmanager
def _replay_bank(enc, view):
    """Use disposable BN buffers during recomputation; never mutate saved tensors."""
    saved = []
    try:
        for name in ('batchnorm1', 'batchnorm2', 'batchnorm21', 'batchnorm3', 'batchnorm31'):
            bn = getattr(enc, name)
            for field in ('running_mean', 'running_var', 'num_batches_tracked'):
                attr = ('sg_' if view == 'sg' else '') + field
                value = getattr(bn, attr)
                saved.append((bn, attr, value))
                setattr(bn, attr, value.clone())
        yield
    finally:
        for bn, attr, value in saved:
            setattr(bn, attr, value)


def fast_view(enc, x, view, *, recompute=True):
    if not enc.training or not torch.is_grad_enabled():
        return encode_view(enc, x, view)

    def layer(z, suffix, pool=False):
        z = F.relu(complex_conv(getattr(enc, 'conv' + suffix), z))
        z = getattr(enc, 'batchnorm' + suffix)(z)
        return pair_max(z) if pool else z

    def early(z):
        # Re-enter the same bank on backward, after the forward context has exited.
        with view_context(enc, view):
            z = layer(z, '1', True)
            z = layer(z, '2', True)
            z = layer(z, '21')
            z = layer(z, '3', True)
            return layer(z, '31')

    # Only the convolutional trunk runs in mixed precision. No stochastic
    # operations occur in the checkpointed prefix. The head remains outside.
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda, cache_enabled=False):
        if recompute:
            z = checkpoint(early, x, use_reentrant=False, preserve_rng_state=False,
                           context_fn=lambda: (nullcontext(), _replay_bank(enc, view)))
        else:
            z = early(x)
        with view_context(enc, view):
            z = layer(z, '4', True)
            z = layer(z, '5')
            z = layer(z, '6', True)
            z = layer(z, '7', True)
            z = layer(z, '71')
            z = layer(z, '8', True)
            z = layer(z, '9', True)
    z = enc.flatten(z.float())
    return F.relu(enc.linear2(F.relu(enc.linear1(z))))


def _benchmark(config, model, domain, labeled, unlabeled, teacher, temperature, receivers, packets):
    """A/B GPU time on identical source-only batches; discard both optimizer states."""
    from copy import deepcopy
    from dataclasses import replace
    from pathlib import Path
    from statistics import median
    import time

    from . import native_iq_train as train
    from . import ra_author_pl as base
    from .native_iq_full8192_star_b_pl095_lowmem import segmented_encode_view

    cfg = replace(star.RECIPE, cross_rx_identity_weight=.20, labeled_ce_floor=.30,
                  label_batch=16, unlabeled_batch=32)
    cache = train._star_teacher_cache(teacher, packets, temperature, 'cuda:0', 32)
    with torch.no_grad():
        direct = (star.forward(teacher, unlabeled[0])[1] / temperature).softmax(1)
        torch.testing.assert_close(cache, direct)

    def measure(fast):
        net, disc = deepcopy(model), deepcopy(domain)
        opt, dom = train._star_optimizers(net, disc, cfg, config)
        star.encode_view = fast_view if fast else segmented_encode_view
        times = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for step in range(5):
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            dom.zero_grad(set_to_none=True)
            with (nullcontext() if fast else torch.autograd.graph.save_on_cpu(pin_memory=True)):
                loss, _ = star.objective(net, disc, labeled, unlabeled, teacher, temperature,
                                         100, cfg, labeled_receivers=receivers,
                                         teacher_prob=cache if fast else None)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite STAR benchmark loss')
            loss.backward()
            for module in (net, disc):
                torch.nn.utils.clip_grad_norm_(module.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            opt.step()
            dom.step()
            torch.cuda.synchronize()
            if step:
                times.append(time.perf_counter() - start)
        return dict(seconds=times, median_seconds=median(times),
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())

    try:
        torch.cuda.empty_cache()
        torch.manual_seed(config['seed'])
        original = measure(False)
        torch.cuda.empty_cache()
        torch.manual_seed(config['seed'])
        accelerated = measure(True)
    finally:
        star.encode_view = fast_view
    result = dict(reference=original, accelerated=accelerated,
                  speedup=original['median_seconds'] / accelerated['median_seconds'],
                  batch=[16, 32], threshold=cfg.pseudo_threshold, seed=config['seed'],
                  scope='E100 training step on a fixed source batch, one warmup, teacher cache built once',
                  target_reads=0, U_truth_reads=0)
    base._write(Path(config['run_root']) / 'step_benchmark.json', result)
    print('STAR_TIMING', result, flush=True)


def smoke(config):
    from .native_iq_star_warm import smoke as source_smoke
    source_smoke(config, benchmark=_benchmark)


def configure(pool=False):
    reference.configure(reference.POOL_RUN if pool else reference.RUN,
                        128 if pool else None, cpu_offload=False)
    runner.RUN = POOL_RUN if pool else RUN
    runner.smoke = smoke
    star.encode_view = fast_view
    original_config = runner.job_config

    def job_config(runtime, kind):
        cfg = original_config(runtime, kind)
        cfg.update(star_cache_frozen_u=True, star_packed_complex_conv=True,
                   star_recompute_through='conv31', star_train_conv_precision='bf16',
                   star_eval_precision='fp32', gpu_memory_fraction=.45)
        return cfg

    runner.job_config = job_config


if __name__ == '__main__':
    configure()
    runner.main()
