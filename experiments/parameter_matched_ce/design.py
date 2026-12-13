"""Use the original eight per-seed configurations, including the precise test handles."""
from pathlib import Path
from experiments.cric_dura_comparison.io import read, write
from experiments.standard_ce_baselines.common import PROJECT

RUN = '20261213-phase1-pamf-ce-parameter-matched-m16-r01'
OLD = '20261027-phase1-pamf-paper-completion-m119-r03'
BASE = Path(PROJECT) / 'runs' / OLD
OUT = Path(PROJECT) / 'runs' / RUN
RELEASE = Path(PROJECT) / 'releases' / RUN
SEEDS = range(2026092701, 2026092709)
PARAMS = {'resnet18_small': 232693, 'cvcnn51': 232136}
STAGES = ('train', 'predict', 'score')
PYTHON = '/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python'
MODULE = 'experiments.parameter_matched_ce.runner'


def build(variant, seed):
    from torch import nn
    if variant == 'resnet18_small':
        from experiments.standard_ce_baselines.model import conv, ResidualBlock, ResNet
        class Small(ResNet):
            def __init__(self):
                nn.Module.__init__(self)
                layers = [conv(2, 16, 7, 2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(3, 2, 1)]
                incoming = 16
                for i, width in enumerate((16, 31, 63, 125)):
                    layers += [ResidualBlock(incoming, width, 2 if i else 1, False),
                               ResidualBlock(width, width, 1, False)]
                    incoming = width
                self.features = nn.Sequential(*layers)
                self.classifier = nn.Linear(incoming, 6)
                for layer in self.modules():
                    if isinstance(layer, nn.Conv1d):
                        nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
        net = Small()
        net._architecture = dict(name='ResNet-18-1D-Small', widths=[16, 31, 63, 125], blocks=[2]*4)
    elif variant == 'cvcnn51':
        from baselines.cvcnn_ce.model import BasicCVCNN
        net = BasicCVCNN(6, input_len=256, base_channels=51, embedding_dim=128, dropout=0.)
        net._architecture = dict(name='BasicCVCNN', complex_channels=[51, 102, 204], embedding=128)
    else:
        raise ValueError(variant)
    if sum(p.numel() for p in net.parameters()) != PARAMS[variant]:
        raise ValueError('Unexpected model size')
    return net


def old_row(seed):
    return f'main_split-architecture-tri_sigtime-CE-E200-s{seed}'


def row_id(variant, seed):
    return f'{variant}-s{seed}'


def original(stage, seed):
    return read(BASE / 'configs' / f'{stage}__{old_row(seed)}.json')


def prepare(commit):
    from experiments.pamf_paper_completion.plan import validate_config
    for seed in SEEDS:
        for stage in STAGES:
            c = original(stage, seed)
            if c['row_id'] != old_row(seed) or c['model_seed'] != seed or c['variant'] != 'pamf_tri_sigtime_ce':
                raise ValueError('Historical row mismatch')
            if stage == 'train':
                validate_config(c)
                resolved = read(Path(c['output_root']) / 'resolved_config.json')
                if any(resolved[k] != v for k, v in c.items()) or resolved['loader_seed'] != seed:
                    raise ValueError('Reference did not use the expected training configuration')
            for variant in PARAMS:
                row = row_id(variant, seed)
                new = dict(c, run_id=RUN, row_id=row, variant=variant,
                           paper_row=dict(c['paper_row'], row_id=row, structure=variant, signature_views=0))
                for key in ('output_root', 'source_output', 'prediction_output'):
                    if key in new:
                        new[key] = new[key].replace(str(BASE), str(OUT)).replace(old_row(seed), row)
                        if OUT not in Path(new[key]).parents:
                            raise ValueError('Output must belong to this run')
                if stage == 'train':
                    new['code_commit'] = commit
                write(OUT / 'configs' / f'{stage}__{row}.json', new)
