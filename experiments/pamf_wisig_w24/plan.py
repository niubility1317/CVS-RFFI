"""Frozen comparison. No LoRa state enters the WiSig run."""
from copy import deepcopy
from pathlib import Path

from experiments.pamf_wisig_branch_style.plan import ORIGINAL_ROW, ORIGINAL_RUN, row_id
from experiments.pamf_repl_view_shuffle.plan import validate_config as validate_pamf

RUN = '20261213-phase1-wisig-pamf-w24-input-s2026092701-r01'
FAST_RUN = '20261213-phase1-wisig-pamf-w24-packed-s2026092701-r01'
BASE_COMMIT = '13df3f7b4758fd62ee45b4d0e4375a170b5d338e'
OWNER = 'codex-wisig-pamf-w24-20261213'
ARMS = ('public', 'packet', 'residual', 'hybrid')


def source_config(runtime, context, arm):
    c = deepcopy(context['original_source_config'])
    validate_pamf(c)
    if arm not in ARMS:
        raise ValueError('Unregistered W24 input')
    row = row_id(arm)
    c.update(run_id=RUN, row_id=row, code_commit=runtime['code_commit'], w24_input=arm,
             output_root=str(Path(runtime['run_root']) / 'F' / row / 'source'),
             repl_row=dict(c['repl_row'], row_id=row))
    if runtime['run_id'] == FAST_RUN:
        prefix = Path(runtime['project']) / 'runs' / RUN / 'F' / row / 'source' / 'segment20'
        c.update(run_id=FAST_RUN, w24_packed=True, shared_prefix=str(prefix))
    return validate(c)


def validate(c):
    arm = c.get('w24_input')
    packed = c.get('w24_packed', False)
    if (arm not in ARMS or c['run_id'] != (FAST_RUN if packed else RUN) or c['row_id'] != row_id(arm)
            or c['repl_row']['row_id'] != c['row_id'] or c.get('parent_source')):
        raise ValueError('WiSig W24 scratch row required')
    source = dict(c, run_id=ORIGINAL_RUN, row_id=ORIGINAL_ROW)
    if packed:
        expected = Path(c['output_root']).parents[3] / RUN / 'F' / c['row_id'] / 'source' / 'segment20'
        if Path(source.pop('shared_prefix')) != expected:
            raise ValueError('Only this input arm’s own original E20 may be resumed')
    validate_pamf(source)
    return c


def check_prefix(c):
    from experiments.pamf_repl_completion.source import parent

    validate(c)
    info = parent(c, c['shared_prefix'])
    old = info['config']
    if (old['run_id'] != RUN or old['code_commit'] != BASE_COMMIT or old.get('parent_source')
            or info['initialization'] != 'scratch' or info['ancestors'] or info['epoch'] != 20
            or info['updates'] != 4440 or old.get('step_offset') != 0):
        raise ValueError('Expected the registered scratch E20')
    for key in ('row_id', 'w24_input', 'view_comparison', 'repl_row', 'source_contract',
                'source_cache', 'model_seed', 'source_rxs', 'source_days', 'trajectory',
                'U_start_epoch', 'unlabeled_batch', 'plain_PL_weight', 'plain_PL_threshold'):
        if old[key] != c[key]:
            raise ValueError('Incompatible W24 prefix: ' + key)
    return info
