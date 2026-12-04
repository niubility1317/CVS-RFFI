"""Publish the independently registered third F0 DURA lineage."""
import argparse
from pathlib import Path

from .f0_dura_extra import RUN, WORKER_MODULE
from . import f0_dura_replicas_publish as original


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssh-config', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    original.RUN = RUN
    original.ROOT = f'{original.PROJECT}/runs/{RUN}'
    original.RELEASE = f'{original.PROJECT}/releases/{RUN}-release'
    original.WORKER_MODULE = WORKER_MODULE
    original.ALLOWED_GPUS = [6]
    original.MIN_FREE_MIB = 16000
    original.publish(args.ssh_config, args.output)
