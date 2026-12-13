"""Frozen comparison. No LoRa state enters the WiSig run."""
from copy import deepcopy
from pathlib import Path

from experiments.pamf_wisig_branch_style.plan import ORIGINAL_ROW, ORIGINAL_RUN, row_id
from experiments.pamf_repl_view_shuffle.plan import validate_config as validate_pamf

RUN = '20261213-phase1-wisig-pamf-w24-input-s2026092701-r01'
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
    return validate(c)


def validate(c):
    arm = c.get('w24_input')
    if (arm not in ARMS or c['run_id'] != RUN or c['row_id'] != row_id(arm)
            or c['repl_row']['row_id'] != c['row_id'] or c.get('parent_source')):
        raise ValueError('WiSig W24 scratch row required')
    validate_pamf(dict(c, run_id=ORIGINAL_RUN, row_id=ORIGINAL_ROW))
    return c
