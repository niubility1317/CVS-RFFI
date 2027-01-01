"""Freeze source models and verify per-record features without a query or model update."""
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import fresh_gallery, reference_open
from .new_population import inspect, load_tail, output
from .reinforce import native_features
from .source import OLD, SEED, SOURCE_RUN, require, read, write, ground_context, frozen, source_rows
from .metrics import threshold
from .worker import array

SEEDS = {f'reader_s{s}': s for s in range(SEED, SEED + 3)}
ROWS = list(SEEDS)
MODELS = ('E50', 'bound18', 'pOwn54')
DEVICES = ('cuda:0', 'cpu')


def validate(cfg):
    require(cfg['source_run'] == SOURCE_RUN and cfg['role'] == 'L_s' and cfg['seeds'] == SEEDS
            and cfg['rows'] == ROWS and cfg['methods'] == list(MODELS)
            and cfg['devices'] == list(DEVICES) and cfg['steps'] == cfg['epochs'] == 0
            and cfg['parents'] == {row: {m: fresh_gallery.parent(m, s) for m in MODELS[1:]}
                                   for row, s in SEEDS.items()},
            'Expected frozen Phase1 readers matched to original L only')


class Packet(torch.nn.Module):
    """Return unmodified backbone output, unit membership embedding and original six logits."""
    def __init__(self, reader, mixed):
        super().__init__()
        self.reader = reader
        self.mixed = mixed
        if mixed:
            self.register_buffer('directions', reference_open.basis(reader.core.id_backbone.cls_head.weight))

    def forward(self, iq):
        if self.mixed:
            native, opened = reference_open.capture(self.reader, iq, .01, self.directions)
        else:
            native = self.reader.features(iq)
            opened = F.normalize(native, dim=1)
        return native, opened, self.reader.classify_features(native)


def trace_batch(net, example, sequence_module, sinc):
    from unittest.mock import patch

    def packet_count(x):
        return x.size(0) if isinstance(x, torch.Tensor) else len(x)

    # The original path signature expands coordinates over 4 * batch paths.
    # Python len would become a literal four in a trace made from a single packet.
    def paired(iq):
        # The historical forward_iq_pair casts the leading size to a Python int.
        # Reuse the same frozen filters and convolution while keeping B symbolic.
        z = sinc(iq.reshape(-1, 1, iq.size(-1)))
        return z.reshape(iq.size(0), 2 * sinc.out_channels, z.size(-1))

    with torch.no_grad(), patch.object(sequence_module, 'len', packet_count, create=True):
        with patch.object(sinc, 'forward_iq_pair', paired):
            return torch.jit.trace(net, example, check_trace=False)


def slope(net, x):
    x = x.detach().clone().requires_grad_(True)
    f = net(x)[1]
    v = torch.linspace(-1., 1., 160, device=x.device)
    return torch.autograd.grad((f * v).sum(), x)[0]


def verify(net, bundle, inputs):
    errors, gradients = [], []
    for first, last in ((0, 1), (1, 6), (6, 90)):
        batch = inputs[first:last]
        with torch.no_grad():
            eager = net(batch)
            traced = bundle(batch)
        for values, width in zip(traced, (160, 160, 6)):
            require(values.shape == (len(batch), width) and bool(values.isfinite().all()),
                    'Invalid serialized output')
        require(torch.equal(eager[2].argmax(1), traced[2].argmax(1)), 'Default predictions changed')
        errors.append([float((a - b).abs().max()) for a, b in zip(eager, traced)])
        a, b = (slope(m, batch) for m in (net, bundle))
        require(bool(a.isfinite().all() and b.isfinite().all()) and float(a.norm()) > 0,
                'Invalid input differential')
        gradients.append(float((a - b).norm() / a.norm()))
    return dict(max_errors=np.max(errors, axis=0).tolist(),
                gradient_relative_error=max(gradients), batches=[1, 5, 84])


def predict(row, models=MODELS, parents=None, *, native_only=False):
    seed = SEEDS[row]
    begin = perf_counter()
    root = Path.cwd().parents[1]
    out = output(row)
    out.mkdir()
    rt, c, files = ground_context(root)
    src = root / 'runs' / SOURCE_RUN / 'F' / f'main_split-repl-shuffled_time-3view-s{seed}' / 'source'
    rt['PAMF_sources'] = {str(seed): str(src)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = frozen(rt, c, 'cuda:0', seed=seed, training_runtime=True)
    x, order, _, _ = source_rows(files, c, 'L_s')
    z, _ = native_features(reader, x[order.ravel()])
    original = threshold(array(z).reshape(15, 6, 70, 160))
    print('CHECKPOINT_SMOKE_PASS', row, os.getpid(), original, flush=True)
    # One record per cell and device for the comparison, a separate trace example.
    probe = torch.utils.dlpack.from_dlpack(np.ascontiguousarray(x[order[:, :, 0].ravel()]))
    trace_input = torch.utils.dlpack.from_dlpack(np.ascontiguousarray(x[order[0, 0, 1:2]]))
    specs = {'E50': dict(source=str(src), tau=original, epoch=50)}
    for name in models[1:]:
        location = fresh_gallery.parent(name, seed) if parents is None else parents[name]
        folder = root / 'runs' / location
        f = inspect(folder, src, seed, c)
        require(abs(f['initial_tau'] - original) < 1e-6, 'Original L threshold mismatch')
        specs[name] = dict(source=str(folder), tau=f['thresholds']['native' if native_only else 'open'], epoch=75)
    write(out / 'freeze.json', dict(row=row, seed=seed, models=specs, updates=0,
                                    target_reads=0, V_reads=0, U_reads=0, classes=OLD))
    from experiments.cvs_feature_sequence50 import features as sequence_module
    tests = []
    for name in models:
        reader.to('cuda:0')
        if name != 'E50':
            load_tail(reader, Path(specs[name]['source']), src)
        net = Packet(reader, name != 'E50' and not native_only).eval().requires_grad_(False)
        for device in DEVICES:
            net.to(device)
            inputs = probe.to(device)
            example = trace_input.to(device)
            with torch.no_grad():
                net(example)
                traced = trace_batch(net, example, sequence_module, reader.core.id_backbone.sinc)
            target = out / (name + '.' + device.split(':')[0] + '.pt')
            torch.jit.save(traced, str(target))
            loaded = torch.jit.load(str(target), map_location=device).eval()
            print('BUNDLE_CHECK', row, name, device, flush=True)
            with torch.jit.optimized_execution(False):
                check = verify(net, loaded, inputs)
            tests.append(dict(model=name, device=device, file=target.name,
                              size=target.stat().st_size, **check))
            del traced, loaded
            print('BUNDLE_WRITTEN', row, name, device, check, flush=True)
    write(out / 'predicted.json', dict(row=row, tests=tests, seconds=perf_counter()-begin,
                                       peak_mib=torch.cuda.max_memory_reserved()/2**20,
                                       torch_version=str(torch.__version__)))


def score(row, models=MODELS):
    out = output(row)
    f = read(out / 'freeze.json')
    pred = read(out / 'predicted.json')
    require(f['row'] == pred['row'] == row and f['seed'] == SEEDS[row] and
            all(f[k] == 0 for k in ('target_reads','V_reads','U_reads','updates')),
            'Invalid frozen packaging input')
    require([(x['model'], x['device']) for x in pred['tests']] ==
            [(m, d) for m in models for d in DEVICES], 'Missing export')
    for item in pred['tests']:
        require(max(item['max_errors']) <= 2e-4 and item['gradient_relative_error'] <= 1e-3
                and (out / item['file']).stat().st_size == item['size'] > 0,
                'Eager and packaged inference disagree')
    write(out / 'complete.json', dict(row=row, tests=pred['tests'], verified=True))
    print('SCORED', row, len(pred['tests']), flush=True)


if __name__ == '__main__':
    (score if sys.argv[2:] == ['score'] else predict)(sys.argv[1])
