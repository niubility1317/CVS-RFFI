"""Formal seven-view prediction and independent scoring for the source-selected routing rule."""

import argparse
from contextlib import contextmanager
from pathlib import Path

from torch import nn

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_best_formal as engine
from experiments.pamf_lora_main import unified_inherited_routing_screen as source
from experiments.pamf_lora_main.unified_native_engine import NativeRestorationEngine
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_inherited_formal'
RUN = '20261201-phase1-unified-inherited-routing-formal-s2026120191-r01'
SCORE_RUN = '20261201-phase1-unified-inherited-routing-score-s2026120191-r01'
SELECTION_COMMIT = '84db36cbb82e92246915d83cc5439577fac815ab'


def source_selection(project):
    root = project / 'runs' / source.SEVEN_RUN
    decision = read(root / 'state.json')
    if (decision.get('status') != 'COMPLETE' or decision.get('source_screen_pass') is not True
            or decision.get('selected') not in source.MODES):
        raise ValueError('Expected a qualified frozen source seven-view routing decision')
    rows = {side: read(root / side / 'screen.json') for side in source.GPUS}
    for side, row in rows.items():
        expected = dict(status='SOURCE_SCREENED', dataset=side, code_commit=SELECTION_COMMIT,
                        parent=source.parent.RUN, parent_commit=source.PARENT_COMMIT, source_role='U_s',
                        packets=256, source_tx_reads=0, source_v_reads=0, target_reads=0,
                        optimizer_steps=0, sample_seed=source.SEVEN_SEED)
        if (any(row.get(key) != value for key, value in expected.items())
                or set(row['views']) != set(source.joint.window_screen.VIEWS)):
            raise ValueError('The frozen seven-view routing matrix differs from the qualified scope')
    if source.source_decision(rows) != decision:
        raise ValueError('The frozen source results differ from the routing decision')
    return decision['selected']


class SelectedRestorer(nn.Module):
    """Adapt the existing scorer's complex tensors to the candidate's reference API."""

    def __init__(self, model, side, mode, *, execution='original'):
        super().__init__()
        if execution not in ('original', 'reuse', 'graph'):
            raise ValueError('Expected a supported unified restoration execution path')
        self.model = model
        self.paired = side == 'wisig'
        self.mode = mode
        self.runtime = (None if execution == 'original'
                        else NativeRestorationEngine(model, routing=mode, graph=execution == 'graph'))

    def forward(self, raw):
        presented = pair(raw) if self.paired else raw
        restored = self.model(presented, routing=self.mode) if self.runtime is None else self.runtime(presented)
        if restored.dtype != presented.dtype or restored.shape != presented.shape:
            raise ValueError('Formal restoration must preserve the reference native I/Q layout')
        return complex_iq(restored) if self.paired else restored


def load_candidate(project, side, *, execution='original'):
    mode = source_selection(project)
    model = source.load_model(project, side, engine.prediction.DEVICE)
    return SelectedRestorer(model, side, mode, execution=execution).eval()


@contextmanager
def predict_identity(mode=None):
    old = engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.load_candidate
    train = engine.training.RUN, engine.training.METHOD
    engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.load_candidate = RUN, SCORE_RUN, MODULE, load_candidate
    engine.training.RUN = source.parent.RUN
    engine.training.METHOD = mode or 'unified_native_routing'
    try:
        yield
    finally:
        engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.load_candidate = old
        engine.training.RUN, engine.training.METHOD = train


def dispatch(runtime):
    rt = read(runtime)
    mode = source_selection(Path(rt['project']))
    with predict_identity(mode):
        engine.dispatch(runtime)


def worker(runtime, part):
    with predict_identity():
        engine.worker(runtime, part)


def score_wisig(runtime):
    with predict_identity():
        engine.score_wisig(runtime)


def publish(repo, output, context, ssh_config):
    with predict_identity():
        engine.publish(repo, output, context, ssh_config)


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    with predict_identity():
        engine.watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score-wisig'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('part', choices=tuple(engine.PARTS))
    pub = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + name, type=Path, required=True)
    local = commands.add_parser('watch-local')
    for name in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--' + name, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    opts = vars(parser.parse_args())
    action = opts.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'score-wisig': score_wisig,
     'publish': publish, 'watch-local': watch_local}[action](**opts)
