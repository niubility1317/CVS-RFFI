"""Frozen comparison settings; all 35 settings use the same three model seeds."""
from pathlib import PurePosixPath

from experiments.pamf_comparison_matrix.plan import settings as previous_settings
from experiments.practical_full_2x2.plan import SEEDS

RUN = '20261207-phase1-ra-pl095-practical-m105-r01'
PROJECT = PurePosixPath('/home/szu2070436088/2510044040/CV-SincNet')
ROOT = PROJECT / 'runs' / RUN
RELEASE = PROJECT / 'releases' / (RUN + '-release')
PYTHON = '/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python'
MODULE = 'experiments.ra_pl095.runner'
COMMAND = [PYTHON, '-u', '-m', MODULE, 'dispatch', '--config', str(RELEASE / 'runtime.json')]
GPUS = (7, 2, 6, 0, 1, 3, 5, 4)
MAX_GPU_WORKERS = 2


def settings():
    return {key: dict(value, seeds=SEEDS) for key, value in previous_settings().items()}


def row_name(setting, seed):
    return f'{setting}-ra-pl095-s{seed}'
